"""Retrieval evaluation against eval/questions.jsonl.

Metrics, per method, over answerable questions (gold not empty):
  hit@1      the first result is a gold article
  recall@5   a gold article is in the top 5 (what the LLM will actually see)
  MRR@10     mean of 1/rank of the first gold article (0 if not in top 10);
             rewards ranking the right article higher, not only finding it

A question counts as found if ANY of its gold articles is retrieved
(q17 accepts both TKHK m.11 and TBK m.227).

Run: uv run python -m mevzuat_rag.evaluate [-m dense bm25 hybrid]
"""

import argparse
import json
import time
from functools import lru_cache
from pathlib import Path

from mevzuat_rag.parse import OUT_FILE as ARTICLES_FILE
from mevzuat_rag.search import METHODS

QUESTIONS = Path("eval/questions.jsonl")
RESULTS = Path("eval/results")


@lru_cache(maxsize=1)
def article_citations() -> dict[str, str]:
    """article_id -> article-level citation ("6502-57A" -> "TKHK m.57/A").

    Looked up, not derived from the chunk citation: "TKHK m.57/A/2" can't be cut at
    "/" because the article number itself contains one.
    """
    with ARTICLES_FILE.open(encoding="utf-8") as f:
        return {a["id"]: a["citation"] for a in map(json.loads, f)}


def first_gold_rank(article_ids: list[str], gold: list[str]) -> int | None:
    cites = article_citations()
    for rank, aid in enumerate(article_ids, start=1):
        if cites[aid] in gold:
            return rank
    return None


def run(methods: list[str]) -> dict:
    questions = [json.loads(line) for line in QUESTIONS.open(encoding="utf-8")]
    answerable = [q for q in questions if q["gold"]]
    report: dict = {"n": len(answerable), "methods": {}}
    for name in methods:
        search = METHODS[name]
        search(answerable[0]["question"], 10)  # warm-up: model / BM25 index load
        rows, t0 = [], time.time()
        for q in answerable:
            hits = search(q["question"], 10)
            rank = first_gold_rank([h.article_id for h in hits], q["gold"])
            rows.append({"id": q["id"], "rank": rank, "top3": [h.citation for h in hits[:3]]})
        n = len(rows)
        report["methods"][name] = {
            "hit@1": sum(r["rank"] == 1 for r in rows) / n,
            "recall@5": sum(r["rank"] is not None and r["rank"] <= 5 for r in rows) / n,
            "mrr@10": sum(1 / r["rank"] for r in rows if r["rank"]) / n,
            "ms_per_query": (time.time() - t0) * 1000 / n,
            "rows": rows,
        }
    return report


def print_report(report: dict) -> None:
    methods = report["methods"]
    print(f"\n{report['n']} answerable questions\n")
    print(f"{'method':12} {'hit@1':>7} {'recall@5':>9} {'MRR@10':>7} {'ms/q':>6}")
    for name, m in methods.items():
        print(f"{name:12} {m['hit@1']:7.2f} {m['recall@5']:9.2f} {m['mrr@10']:7.2f} {m['ms_per_query']:6.0f}")

    # Per-question ranks side by side: where does each method win or lose?
    names = list(methods)
    print("\nrank of first gold article (- = not in top 10)")
    print("id   " + "".join(f"{n:>11}" for n in names))
    for i, row in enumerate(methods[names[0]]["rows"]):
        ranks = [methods[n]["rows"][i]["rank"] for n in names]
        if len(set(ranks)) > 1 or ranks[0] != 1:  # only show interesting rows
            print(f"{row['id']:5}" + "".join(f"{(r or '-'):>11}" for r in ranks))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("-m", "--methods", nargs="+", choices=METHODS, default=list(METHODS))
    ap.add_argument("--save", help="write the report to eval/results/<name>.json")
    args = ap.parse_args()
    report = run(args.methods)
    print_report(report)
    if args.save:
        RESULTS.mkdir(parents=True, exist_ok=True)
        out = RESULTS / f"{args.save}.json"
        out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
