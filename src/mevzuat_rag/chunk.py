"""Turn articles into retrieval chunks.

Rules:
- One chunk per article when it fits (most do: median article is ~350 chars).
- Longer articles are split on fıkra boundaries, greedily packing whole fıkras
  up to MAX_CHARS. A fıkra is never cut unless it alone exceeds MAX_CHARS
  (e.g. a long definitions list); then it is split on its list lines (bentler).
- Every chunk starts with a header naming the law, article, title and section.
  Without it, a chunk like "(2) Bu süre iki aydır." carries no signal about
  *what* it is about, and neither the embedding nor the LLM could tell.
- Repealed (mülga) articles are left out: they have no content to answer from.

Run: uv run python -m mevzuat_rag.chunk  ->  data/chunks.jsonl
"""

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

from mevzuat_rag.parse import OUT_FILE as ARTICLES_FILE

CHUNKS_FILE = Path("data/chunks.jsonl")
MAX_CHARS = 1500  # ~400-500 tokens of Turkish; well inside bge-m3's window


@dataclass
class Chunk:
    id: str
    article_id: str
    citation: str  # "İşK m.15" or, for a part of an article, "TTK m.401/1-3"
    law_no: str
    law_short: str
    law_name: str
    title: str
    section: str
    fikra_from: int  # 1-based
    fikra_to: int
    url: str
    header: str
    body: str

    @property
    def text(self) -> str:
        """What gets embedded and what the LLM reads."""
        return f"{self.header}\n{self.body}"


def header_for(a: dict) -> str:
    parts = [f"{a['law_name']} ({a['citation']})"]
    if a["title"]:
        parts.append(a["title"])
    head = " - ".join(parts)
    return f"{head}\n[{a['section']}]" if a["section"] else head


def split_long(text: str, limit: int) -> list[str]:
    """Split one oversized fıkra on its lines, then sentences, packing greedily."""
    pieces = text.split("\n")
    if len(pieces) == 1:
        pieces = re.split(r"(?<=[.;])\s+", text)
    out: list[str] = []
    for piece in pieces:
        if out and len(out[-1]) + 1 + len(piece) <= limit:
            out[-1] += "\n" + piece
        else:
            out.append(piece)
    return out


def pack(fikras: list[str], limit: int) -> list[tuple[int, int, str]]:
    """Greedily group consecutive fıkras. Returns (from, to, text), 1-based."""
    groups: list[tuple[int, int, str]] = []
    for i, f in enumerate(fikras, start=1):
        for part in split_long(f, limit) if len(f) > limit else [f]:
            if groups and groups[-1][1] in (i, i - 1) and len(groups[-1][2]) + 1 + len(part) <= limit:
                start, _, txt = groups[-1]
                groups[-1] = (start, i, f"{txt}\n{part}")
            else:
                groups.append((i, i, part))
    return groups


def chunks_for(a: dict) -> list[Chunk]:
    if a["repealed"] or not a["paragraphs"]:
        return []
    groups = pack(a["paragraphs"], MAX_CHARS)
    single = len(groups) == 1
    out = []
    for n, (start, end, body) in enumerate(groups):
        cite = a["citation"]
        if not single:
            cite += f"/{start}" if start == end else f"/{start}-{end}"
        out.append(
            Chunk(
                id=f"{a['id']}#{n}",
                article_id=a["id"],
                citation=cite,
                law_no=a["law_no"],
                law_short=a["law_short"],
                law_name=a["law_name"],
                title=a["title"],
                section=a["section"],
                fikra_from=start,
                fikra_to=end,
                url=a["url"],
                header=header_for(a),
                body=body,
            )
        )
    return out


def load_chunks() -> list[Chunk]:
    with CHUNKS_FILE.open(encoding="utf-8") as f:
        return [Chunk(**json.loads(line)) for line in f]


def main() -> None:
    with ARTICLES_FILE.open(encoding="utf-8") as f:
        articles = [json.loads(line) for line in f]
    chunks = [c for a in articles for c in chunks_for(a)]
    with CHUNKS_FILE.open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(asdict(c), ensure_ascii=False) + "\n")
    lens = sorted(len(c.text) for c in chunks)
    split = len({c.article_id for c in chunks if not c.id.endswith("#0") or "/" in c.citation})
    print(
        f"{len(articles)} articles -> {len(chunks)} chunks ({split} articles split) | "
        f"chars p50={lens[len(lens) // 2]} p95={lens[int(len(lens) * 0.95)]} max={lens[-1]}"
    )
    print(f"wrote {CHUNKS_FILE}")


if __name__ == "__main__":
    main()
