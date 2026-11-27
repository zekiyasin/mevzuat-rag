"""Query rewriting: everyday Turkish -> the vocabulary the law uses.

The eval showed every remaining dense-search miss is the same failure: the user
says "iade", "reşit", "maaşım yatmazsa"; the law says "cayma hakkı", "ergin",
"ücretin ödenmemesi". An LLM knows that mapping. The rewrite is used as an
extra search query next to the original (see search.rewrite_search).

The rewriter must NOT name article numbers: then retrieval would be measuring
the model's memory of the law, not our search, and a wrong remembered number
would be sent straight into the index.

Rewrites are cached in eval/cache/rewrites.json: the eval re-runs for free and
gives the same numbers every time.
"""

import json
from pathlib import Path

from pydantic import BaseModel, Field

from mevzuat_rag.llm import FALLBACK, MODEL, check_refusal, client

CACHE = Path("eval/cache/rewrites.json")
# The web API turns this off: user questions must not be written into the eval
# cache (privacy, and concurrent requests would race on the file).
DISK_CACHE = True

SYSTEM = """Sen Türk hukuku terminolojisine hâkim bir arama asistanısın.
Görevin: kullanıcının günlük dille sorduğu soruyu, Türk kanun metinlerinde geçen
terimlerle yazılmış kısa bir arama sorgusuna çevirmek.

Kurallar:
- Kanunun kullandığı kelimeleri seç (örnek: "iade" -> "cayma hakkı", "reşit" -> "ergin",
  "maaş" -> "ücret", "aldatma" -> "zina", "işten çıkarma" -> "iş sözleşmesinin feshi").
- Madde numarası, kanun numarası veya kanun kısaltması YAZMA. Sadece kavramlar.
- Soruda olmayan bir konu ekleme; sorunun kapsamını daraltma veya genişletme.
- Sorgu tek cümle, en fazla 20 kelime olsun."""

# Stricter variant, measured against SYSTEM: the default prompt sometimes writes the
# answer into the query ("erginlik yaşı on sekiz yaşın doldurulması"), i.e. HyDE-like.
# Useful, but a wrongly remembered answer would steer retrieval to the wrong article.
STRICT_RULE = (
    "\n- Sorunun CEVABINI yazma (süre, yaş, tutar, oran, evet/hayır yok). "
    "Sadece sorunun konusunu kanun diliyle ifade et."
)
PROMPTS = {"default": SYSTEM, "strict": SYSTEM + STRICT_RULE}


class Rewrite(BaseModel):
    search_query: str = Field(description="Kanun diliyle yazılmış arama sorgusu")
    legal_terms: list[str] = Field(description="Sorguda kullanılan hukuki terimler")


def _cache_file(prompt: str) -> Path:
    return CACHE if prompt == "default" else CACHE.with_name(f"rewrites-{prompt}.json")


def rewrite(question: str, prompt: str = "default") -> Rewrite:
    cache_file = _cache_file(prompt)
    use_disk = DISK_CACHE and cache_file.exists()
    cache = json.loads(cache_file.read_text(encoding="utf-8")) if use_disk else {}
    if question in cache:
        return Rewrite(**cache[question])
    response = client().beta.messages.parse(
        model=MODEL,
        max_tokens=2000,
        system=PROMPTS[prompt],
        messages=[{"role": "user", "content": question}],
        output_format=Rewrite,
        output_config={"effort": "low"},  # a vocabulary lookup, not a reasoning task
        **FALLBACK,
    )
    check_refusal(response)
    result = response.parsed_output
    if not DISK_CACHE:
        return result
    cache[question] = result.model_dump()
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    import sys

    r = rewrite(" ".join(sys.argv[1:]))
    print(r.search_query, "\n", r.legal_terms)
