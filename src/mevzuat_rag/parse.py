"""Parse raw law HTML into structured articles (madde) and paragraphs (fıkra).

Why article-level and not fixed-size chunks: in law, the article is the unit
people cite and the unit the answer must point to. A fixed 500-token window
would cut articles in half and glue unrelated ones together.

The HTML is one <p> per paragraph. Two layouts exist:
  old (e.g. 4857):  "Madde 15 - text"           each <p> after it is a fıkra
  new (e.g. 6698):  "MADDE 1- (1) text"         fıkras are numbered "(n)"
A heading <p> (the article title, e.g. "Deneme süreli iş sözleşmesi") sits
right before each article line.

Run: uv run python -m mevzuat_rag.parse  ->  data/articles.jsonl
"""

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

from bs4 import BeautifulSoup

from mevzuat_rag.fetch import RAW_DIR
from mevzuat_rag.laws import LAWS, Law

OUT_FILE = Path("data/articles.jsonl")

ARTICLE_RE = re.compile(
    r"^(?P<kind>Ek\s+|Geçici\s+)?Madde\s+(?P<no>\d+(?:\s*/\s*[A-ZÇĞİÖŞÜ])?)\s*[-–—.]+\s*(?P<rest>.*)$",
    re.IGNORECASE,
)
# What follows the law's last article: provisions of amending laws that were not
# merged into the text ("İŞLENEMEYEN HÜKÜMLER", their own article numbers clash with
# ours) and the amendment table. Neither is this law's text.
TAIL_RE = re.compile(
    r"KANUNA İŞLENEMEYEN HÜKÜMLER|SAYILI KANUNA EK VE DEĞİŞİKLİK|YÜRÜRLÜĞE GİRİŞ TARİHLERİNİ GÖSTERİR"
)
FOOTNOTE_MARK_RE = re.compile(r"\[\d+\]")
NUMBERED_FIKRA_RE = re.compile(r"^\(\d+\)")
BENT_RE = re.compile(r"^([a-zçğıöşü]{1,2}|\d{1,2})\)\s")  # "a) ...", "ç) ...", "1) ..."
SECTION_RE = re.compile(r"(KISIM|BÖLÜM|KİTAP|AYIRIM)$")


@dataclass
class Article:
    law_no: str
    law_short: str
    law_name: str
    kind: str  # "" | "Ek" | "Geçici"
    no: str  # "15", "5/A"
    title: str
    section: str  # e.g. "İKİNCİ BÖLÜM - İş Sözleşmesi"
    paragraphs: list[str] = field(default_factory=list)
    repealed: bool = False
    url: str = ""

    @property
    def id(self) -> str:
        kind = {"Ek": "ek-", "Geçici": "gecici-"}.get(self.kind, "")
        return f"{self.law_no}-{kind}{self.no.replace('/', '').replace(' ', '')}"

    @property
    def citation(self) -> str:
        prefix = f"{self.kind} " if self.kind else ""
        return f"{self.law_short} {prefix}m.{self.no}"


def clean(text: str) -> str:
    text = FOOTNOTE_MARK_RE.sub("", text)
    return re.sub(r"\s+", " ", text).strip()


def paragraphs_of(html: str) -> list[str]:
    soup = BeautifulSoup(html, "html.parser")
    # Some laws (e.g. TBK) put article titles in <h1>-<h6>, others in <p>; keep document order.
    blocks = soup.find_all(["p", "h1", "h2", "h3", "h4", "h5", "h6"])
    out = [clean(b.get_text(" ")) for b in blocks]
    return [p for p in out if p]


def article_kind(raw: str | None) -> str:
    # str.capitalize() breaks Turkish "İ" ("GEÇİCİ" -> "Geçi̇ci̇"), so map explicitly.
    raw = (raw or "").strip().lower()
    if not raw:
        return ""
    return "Ek" if raw.startswith("ek") else "Geçici"


def is_heading(p: str) -> bool:
    """A short line that is not a sentence: article titles, sub-headings.

    Headings may look like list items (TTK: "a) Kollektif ve komandit şirketler");
    real list items end with punctuation, which is what tells them apart.
    Lines starting with "(" are notes on the previous article such as
    "(Mülga üçüncü fıkra: ...)", never headings.
    """
    return len(p) < 160 and not p.endswith((".", ":", ";", ",")) and not p.startswith("(")


def is_caps(p: str) -> bool:
    letters = [c for c in p if c.isalpha()]
    return bool(letters) and p == p.upper() and len(p) < 120


def split_fikras(lines: list[str]) -> list[str]:
    """Group raw <p> lines of one article into fıkras.

    Bent lines ("a) ...") and closing lines ("ifade eder.") belong to the fıkra
    that introduced them, so they are merged into the previous fıkra.
    """
    numbered = bool(lines) and bool(NUMBERED_FIKRA_RE.match(lines[0]))
    fikras: list[str] = []
    for line in lines:
        starts_new = NUMBERED_FIKRA_RE.match(line) if numbered else not BENT_RE.match(line)
        if fikras and (not starts_new or (fikras[-1].endswith(":") and not numbered)):
            fikras[-1] += "\n" + line
        else:
            fikras.append(line)
    return fikras


def parse_law(law: Law, html: str) -> list[Article]:
    ps = paragraphs_of(html)
    articles: list[Article] = []
    body: list[str] = []  # lines of the article being read
    own_lines = 0  # how many lines of `body` came from the article line itself
    section = ""
    section_open = False  # the line after "BİRİNCİ BÖLÜM" is its name

    def close_current() -> None:
        if articles:
            articles[-1].paragraphs = split_fikras(body)
            first = articles[-1].paragraphs[0] if articles[-1].paragraphs else ""
            articles[-1].repealed = first.startswith("(Mülga") and len(first) < 300

    for p in ps:
        if TAIL_RE.search(p):
            break
        m = ARTICLE_RE.match(p)
        if m:
            # The heading lines just before this article belong to it, not to the previous one.
            # Never take the previous article's own first line: a repealed article is a single
            # short "(Mülga: ...)" line that would otherwise look like a heading.
            headings: list[str] = []
            while len(body) > own_lines and is_heading(body[-1]):
                headings.insert(0, body.pop())
            close_current()
            articles.append(
                Article(
                    law_no=law.no,
                    law_short=law.short,
                    law_name=law.name,
                    kind=article_kind(m["kind"]),
                    no=re.sub(r"\s+", "", m["no"]).upper(),
                    # TBK-style nested headings ("E. Genel işlem koşulları", "I. Genel olarak")
                    # are joined so the parent topic stays with the article.
                    title=" / ".join(headings),
                    section=section,
                    url=law.page_url,
                )
            )
            body = [m["rest"]] if m["rest"] else []
            own_lines = len(body)
            section_open = False
            continue
        if is_caps(p) and SECTION_RE.search(p):
            section, section_open = p, True
            continue
        if section_open and is_heading(p) and not is_caps(p):
            section = f"{section} - {p}"
            section_open = False
            continue
        # Lines before the first article are buffered too, so article 1 gets its title;
        # the rest of the law header is discarded when article 1 starts.
        body.append(p)
    close_current()
    return articles


def parse_all() -> list[Article]:
    all_articles: list[Article] = []
    for law in LAWS:
        path = RAW_DIR / f"{law.no}.html"
        if not path.exists():
            raise SystemExit(f"missing {path}; run: uv run python -m mevzuat_rag.fetch")
        arts = parse_law(law, path.read_text(encoding="utf-8"))
        no_title = sum(1 for a in arts if not a.title)
        repealed = sum(1 for a in arts if a.repealed)
        ids = [a.id for a in arts]
        dupes = len(ids) - len(set(ids))
        print(
            f"{law.short:5} {len(arts):5} articles | {repealed:3} repealed"
            f" | {no_title:3} without title | {dupes} duplicate ids"
        )
        all_articles.extend(arts)
    return all_articles


def main() -> None:
    articles = parse_all()
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    with OUT_FILE.open("w", encoding="utf-8") as f:
        for a in articles:
            row = {"id": a.id, "citation": a.citation, **asdict(a)}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"wrote {len(articles)} articles -> {OUT_FILE}")


if __name__ == "__main__":
    main()
