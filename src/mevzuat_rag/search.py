"""Retrieval: dense (vector), keyword (Postgres FTS or BM25) and hybrid (RRF).

Why hybrid: dense search understands paraphrase ("işten çıkarılma" ~ "fesih")
but can miss exact terms; keyword search nails exact terms ("cayma", "kefalet")
but has no notion of meaning. Reciprocal Rank Fusion combines the two ranked
lists without having to calibrate their very different score scales.

Measured result (eval/questions.jsonl): on everyday-language questions dense
alone wins and fusion makes it worse; see README. Hybrid is kept for comparison.

Run: uv run python -m mevzuat_rag.search "deneme süresi en fazla kaç ay?" -m dense
"""

import argparse
import re
from dataclasses import dataclass, replace
from functools import lru_cache

import snowballstemmer
from rank_bm25 import BM25Okapi

from mevzuat_rag.chunk import load_chunks
from mevzuat_rag.db import connect
from mevzuat_rag.embed import embed_query

CANDIDATES = 50  # how deep each method's list goes before fusion
RRF_K = 60  # standard RRF constant: damps the advantage of rank 1 over rank 2

FIELDS = "id, article_id, citation, title, text, url"


@dataclass
class Hit:
    id: str
    article_id: str
    citation: str
    title: str
    text: str
    url: str
    score: float


def best_per_article(hits: list[Hit], k: int) -> list[Hit]:
    """Keep each article's best-scoring chunk.

    Long articles are split into parts; without this, one article (e.g. KVKK m.9,
    four parts) can take the whole top 5 and push out every other candidate.
    """
    seen: set[str] = set()
    out = []
    for h in hits:  # already sorted best-first
        if h.article_id not in seen:
            seen.add(h.article_id)
            out.append(h)
        if len(out) == k:
            break
    return out


# --- dense ---------------------------------------------------------------------------


def vector_search(query: str, k: int = 5) -> list[Hit]:
    q = embed_query(query)
    with connect() as conn:
        rows = conn.execute(
            f"""
            SELECT {FIELDS}, 1 - (embedding <=> %s) AS score   -- <=> is cosine distance
            FROM chunks ORDER BY embedding <=> %s LIMIT %s
            """,
            (q, q, k * 4),  # over-fetch, then collapse parts of the same article
        ).fetchall()
    return best_per_article([Hit(*r) for r in rows], k)


# --- keyword: Postgres full-text search ---------------------------------------------


def fts_search(query: str, k: int = 5) -> list[Hit]:
    """Postgres FTS with the built-in Turkish stemmer.

    Terms are OR-ed: plainto_tsquery would AND them, and a chunk rarely contains
    every word of a natural-language question. Caveat measured in the eval:
    ts_rank_cd has no IDF, so "gün" counts as much as "cayma".
    """
    with connect() as conn:
        rows = conn.execute(
            f"""
            WITH q AS (
                SELECT to_tsquery('turkish', string_agg(lexeme, ' | ')) AS tsq
                FROM unnest(to_tsvector('turkish', %s))
            )
            SELECT {FIELDS}, ts_rank_cd(tsv, q.tsq) AS score
            FROM chunks, q WHERE tsv @@ q.tsq
            ORDER BY score DESC LIMIT %s
            """,
            (query, k * 4),
        ).fetchall()
    return best_per_article([Hit(*r) for r in rows], k)


# --- keyword: BM25 (in memory) -------------------------------------------------------

_stemmer = snowballstemmer.stemmer("turkish")
STOPWORDS = set(
    "ve veya ile bir bu şu o da de mi mı mu mü ne nasıl kaç hangi için gibi daha en çok "
    "ama ancak ise ki her olan olarak olur olabilir midir mıdır var yok nedir neler "
    "ben benim beni sen biz siz onlar kadar sonra önce".split()
)


def tokenize(text: str) -> list[str]:
    # Turkish-aware lowercasing: Python's lower() turns "I" into "i", not "ı".
    text = text.replace("I", "ı").replace("İ", "i").lower()
    words = [w for w in re.findall(r"\w+", text) if w not in STOPWORDS and not w.isdigit()]
    return _stemmer.stemWords(words)


@lru_cache(maxsize=1)
def _bm25_index() -> tuple[BM25Okapi, list[Hit]]:
    chunks = load_chunks()
    docs = [Hit(c.id, c.article_id, c.citation, c.title, c.text, c.url, 0.0) for c in chunks]
    return BM25Okapi([tokenize(c.text) for c in chunks]), docs


def bm25_search(query: str, k: int = 5) -> list[Hit]:
    """Classic BM25: rare terms weigh more (IDF), long chunks are length-normalized."""
    index, docs = _bm25_index()
    scores = index.get_scores(tokenize(query))
    order = scores.argsort()[::-1][: k * 4]
    return best_per_article([replace(docs[i], score=float(scores[i])) for i in order], k)


# --- hybrid --------------------------------------------------------------------------


def rrf(*ranked_lists: list[Hit], k: int = 5, weights: list[float] | None = None) -> list[Hit]:
    """Reciprocal Rank Fusion at article level: score = sum(w / (RRF_K + rank)).

    Uses ranks only, so a cosine of 0.7 and a BM25 score of 14.2 never need
    to be put on the same scale. `weights` lets a weaker list count for less.
    """
    weights = weights or [1.0] * len(ranked_lists)
    fused: dict[str, float] = {}
    best: dict[str, Hit] = {}
    for hits, w in zip(ranked_lists, weights):
        for rank, h in enumerate(hits, start=1):
            fused[h.article_id] = fused.get(h.article_id, 0.0) + w / (RRF_K + rank)
            best.setdefault(h.article_id, h)  # first list's chunk wins (dense, by call order)
    order = sorted(fused, key=fused.get, reverse=True)[:k]
    return [replace(best[a], score=fused[a]) for a in order]


def hybrid_search(query: str, k: int = 5, keyword: str = "bm25", kw_weight: float = 1.0) -> list[Hit]:
    kw = bm25_search if keyword == "bm25" else fts_search
    return rrf(
        vector_search(query, CANDIDATES), kw(query, CANDIDATES), k=k, weights=[1.0, kw_weight]
    )


# --- query rewriting (day 4) --------------------------------------------------------


def rewritten_search(query: str, k: int = 5, prompt: str = "default") -> list[Hit]:
    """Dense search with the LLM's legal-vocabulary rewrite instead of the question."""
    from mevzuat_rag.rewrite import rewrite  # lazy: only this path needs the API

    return vector_search(rewrite(query, prompt).search_query, k)


def rewrite_fused_search(query: str, k: int = 5) -> list[Hit]:
    """Dense(original) + dense(rewrite), fused with RRF.

    Unlike yesterday's dense+BM25 fusion, both lists here are strong, so the
    fusion should not drag the better one down. The original question is kept
    because a rewrite can also drift away from what was asked.
    """
    from mevzuat_rag.rewrite import rewrite

    rw = rewrite(query).search_query
    return rrf(vector_search(query, CANDIDATES), vector_search(rw, CANDIDATES), k=k)


METHODS = {
    "dense": vector_search,
    "fts": fts_search,
    "bm25": bm25_search,
    "hybrid": hybrid_search,
    "hybrid_fts": lambda q, k=5: hybrid_search(q, k, keyword="fts"),
    "rewrite": rewritten_search,
    "rewrite_strict": lambda q, k=5: rewritten_search(q, k, prompt="strict"),
    "rewrite_fused": rewrite_fused_search,
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("query")
    ap.add_argument("-k", type=int, default=5)
    # dense is the default because it won the eval (see README, "Retrieval results")
    ap.add_argument("-m", "--method", choices=METHODS, default="dense")
    args = ap.parse_args()
    for i, h in enumerate(METHODS[args.method](args.query, args.k), start=1):
        body = h.text.split("\n", 2)[-1].replace("\n", " ")
        print(f"{i}. [{h.score:.3f}] {h.citation} - {h.title}\n   {body[:200]}\n")


if __name__ == "__main__":
    main()
