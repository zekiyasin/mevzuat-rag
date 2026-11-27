"""Answer a question from retrieved articles, with citations.

Each retrieved article is passed as its own `document` block with citations
enabled. The API then returns the answer as text blocks, each carrying the exact
span it relies on (cited_text + document_index). That is stronger than asking the
model to "write [1] after each sentence": a citation points to a real quoted span
of a real retrieved article, so it can be checked mechanically.

The full article is sent, not only the matching chunk: an answer about
"deneme süresi" needs the whole article, including the fıkra that did not match.

Run: uv run python -m mevzuat_rag.answer "Deneme süresi en fazla kaç ay olabilir?"
"""

import argparse
import json
from dataclasses import dataclass, field
from functools import lru_cache

from mevzuat_rag.chunk import header_for
from mevzuat_rag.llm import FALLBACK, MODEL, check_refusal, client
from mevzuat_rag.parse import OUT_FILE as ARTICLES_FILE
from mevzuat_rag.search import Hit, rewritten_search

NOT_FOUND = "Verilen kanun maddelerinde bu sorunun cevabı yok."

SYSTEM = f"""Sen Türk mevzuatı hakkında soruları cevaplayan bir asistansın.
Sana kullanıcının sorusu ve bir arama sisteminin bulduğu kanun maddeleri verilecek.

Kurallar:
- SADECE verilen kanun maddelerine dayanarak cevap ver. Kendi bilgini ekleme.
- Her iddiayı dayandığı madde metninden alıntılayarak destekle.
- Verilen maddeler soruyu cevaplamıyorsa, tahmin yürütme ve yalnızca şunu yaz:
  "{NOT_FOUND}"
- Kısmen cevaplıyorsa, cevaplanan kısmı ver ve neyin maddelerde olmadığını açıkça söyle.
- Madde metni bir tutarın veya sürenin başka bir makamca (örneğin Cumhurbaşkanı)
  değiştirilebileceğini söylüyorsa, güncel değerin farklı olabileceğini belirt.
- Kısa ve sade Türkçe yaz; hukukçu olmayan biri anlayabilmeli. 2-5 cümle yeterli.
- Bu genel bilgidir, hukuki danışmanlık değildir; bunu ayrıca söylemene gerek yok,
  arayüz zaten belirtiyor."""


@dataclass
class Citation:
    citation: str  # "İşK m.15"
    url: str
    cited_text: str


@dataclass
class Answer:
    question: str
    text: str  # answer with [n] markers
    citations: list[Citation] = field(default_factory=list)  # n-1 -> source
    sources: list[Hit] = field(default_factory=list)  # everything that was retrieved
    not_found: bool = False
    usage: dict = field(default_factory=dict)


@lru_cache(maxsize=1)
def _articles() -> dict[str, dict]:
    with ARTICLES_FILE.open(encoding="utf-8") as f:
        return {a["id"]: a for a in map(json.loads, f)}


def _document(hit: Hit) -> dict:
    a = _articles()[hit.article_id]
    return {
        "type": "document",
        "source": {"type": "text", "media_type": "text/plain", "data": "\n".join(a["paragraphs"])},
        "title": header_for(a).split("\n")[0],  # "İş Kanunu (İşK m.15) - Deneme süreli ..."
        "citations": {"enabled": True},
    }


def answer(question: str, k: int = 5) -> Answer:
    # Best retrieval in the eval (recall@5 = 1.00), see README "Query rewriting".
    hits = rewritten_search(question, k)
    response = client().beta.messages.create(
        model=MODEL,
        max_tokens=4000,
        system=SYSTEM,
        messages=[
            {
                "role": "user",
                # documents first, question last: the documented order for long context
                "content": [*(_document(h) for h in hits), {"type": "text", "text": question}],
            }
        ],
        output_config={"effort": "medium"},
        **FALLBACK,
    )
    check_refusal(response)

    # Stitch text blocks together; each cited block gets [n] markers pointing at sources.
    parts: list[str] = []
    citations: list[Citation] = []
    index_of: dict[tuple[int, str], int] = {}
    for block in response.content:
        if block.type != "text":
            continue  # thinking blocks etc.
        parts.append(block.text)
        for c in block.citations or []:
            key = (c.document_index, c.cited_text)
            if key not in index_of:
                hit = hits[c.document_index]
                # Article-level citation from the article record, not by cutting the chunk
                # citation at "/": article numbers themselves can contain one ("TKHK m.57/A").
                article_cite = _articles()[hit.article_id]["citation"]
                citations.append(Citation(article_cite, hit.url, c.cited_text))
                index_of[key] = len(citations)
            parts.append(f"[{index_of[key]}]")
    text = "".join(parts).strip()
    return Answer(
        question=question,
        text=text,
        citations=citations,
        sources=hits,
        not_found=NOT_FOUND in text and not citations,
        usage={"input": response.usage.input_tokens, "output": response.usage.output_tokens},
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    args = ap.parse_args()
    a = answer(args.question)
    print(f"\n{a.text}\n")
    for n, c in enumerate(a.citations, start=1):
        print(f"[{n}] {c.citation}: \"{c.cited_text.strip()[:160]}\"")
    print("\nbulunan maddeler:", ", ".join(h.citation for h in a.sources))
    print(f"tokens: {a.usage}")


if __name__ == "__main__":
    main()
