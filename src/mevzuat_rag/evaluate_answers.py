"""End-to-end answer evaluation (retrieval + generation) on eval/questions.jsonl.

Checks that need no human judgement:
  answerable questions (gold not empty)
    answered          the model gave an answer instead of "not found"
    cites_gold        at least one citation points to a gold article
    all_cites_valid   every citation's quoted text really occurs in the cited article
                      (guards against invented quotes)
  unanswerable questions (gold empty)
    refused           the model said "not found" instead of answering from
                      unrelated articles

Whether the answer is *correct* still needs reading: answers are saved to
eval/results/answers.jsonl for that.

Run: uv run python -m mevzuat_rag.evaluate_answers
"""

import json
from dataclasses import asdict

from mevzuat_rag.answer import _articles, answer
from mevzuat_rag.evaluate import QUESTIONS, RESULTS


def quote_is_real(citation: str, cited_text: str, by_citation: dict[str, str]) -> bool:
    text = by_citation.get(citation, "")
    return cited_text.strip()[:200] in text


def main() -> None:
    questions = [json.loads(line) for line in QUESTIONS.open(encoding="utf-8")]
    by_citation = {a["citation"]: "\n".join(a["paragraphs"]) for a in _articles().values()}
    rows = []
    for q in questions:
        a = answer(q["question"])
        cited = {c.citation for c in a.citations}
        row = {
            "id": q["id"],
            "question": q["question"],
            "gold": q["gold"],
            "answer": a.text,
            "citations": [asdict(c) for c in a.citations],
            "retrieved": [h.citation for h in a.sources],
            "not_found": a.not_found,
            "cites_gold": bool(cited & set(q["gold"])),
            "all_cites_valid": all(quote_is_real(c.citation, c.cited_text, by_citation) for c in a.citations),
            "usage": a.usage,
        }
        rows.append(row)
        mark = "∅" if a.not_found else ("✓" if row["cites_gold"] else "✗")
        print(f"{mark} {q['id']} {q['question'][:60]:60} cites: {', '.join(sorted(cited)) or '-'}")

    answerable = [r for r in rows if r["gold"]]
    unanswerable = [r for r in rows if not r["gold"]]
    n = len(answerable)
    tokens_in = sum(r["usage"]["input"] for r in rows)
    tokens_out = sum(r["usage"]["output"] for r in rows)
    print(f"\nanswerable ({n})")
    print(f"  answered         {sum(not r['not_found'] for r in answerable)}/{n}")
    print(f"  cites gold       {sum(r['cites_gold'] for r in answerable)}/{n}")
    print(f"  quotes all real  {sum(r['all_cites_valid'] for r in rows)}/{len(rows)} (all questions)")
    print(f"unanswerable ({len(unanswerable)})")
    print(f"  refused          {sum(r['not_found'] for r in unanswerable)}/{len(unanswerable)}")
    # claude-opus-5-5: $4 / $20 per million input / output tokens
    cost = tokens_in * 4 / 1e6 + tokens_out * 20 / 1e6
    print(f"tokens in {tokens_in:,} / out {tokens_out:,}  ≈ ${cost:.2f} for {len(rows)} answers")

    RESULTS.mkdir(parents=True, exist_ok=True)
    out = RESULTS / "answers.jsonl"
    with out.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
