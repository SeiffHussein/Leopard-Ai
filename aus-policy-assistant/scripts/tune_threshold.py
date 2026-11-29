"""Pick MIN_RETRIEVAL_SCORE from the dev set (never from the frozen eval set).

    python scripts/tune_threshold.py

Prints each dev question's best retrieval score, sorted, so you can see where
answerable and out-of-scope questions separate. The threshold is a cheap
first filter: it must never refuse a real question, and it stops as many
out-of-scope questions as it can before the LLM is called. Questions that
sound like AUS policy but aren't covered ("not_in_docs") are left to the
LLM's refusal, so they are shown but not used for the suggestion.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402
from src.retrieve import detect_level, retrieve  # noqa: E402

DEV_SET = config.ROOT / "eval" / "dev_questions.jsonl"
MARGIN = 0.02   # when the groups overlap, stay this far below the lowest answerable score


def main() -> None:
    items = [json.loads(line) for line in DEV_SET.read_text().splitlines() if line.strip()]
    rows = []
    for item in items:
        top = retrieve(item["question"], detect_level(item["question"]), k=1)[0]
        rows.append((top.score, item["kind"], item["id"], item["question"], top.doc_id))
    for score, kind, qid, question, doc_id in sorted(rows, reverse=True):
        print(f"{score:.3f}  {kind:12} {qid}  {question[:55]:55} -> {doc_id}")

    answerable = [r[0] for r in rows if r[1] == "answerable"]
    off_topic = [r[0] for r in rows if r[1] == "out_of_scope"]
    lo, hi = min(answerable), max(off_topic)
    print(f"\nlowest answerable: {lo:.3f}   highest out-of-scope: {hi:.3f}")
    if hi < lo:
        print(f"separable: a threshold of {(lo + hi) / 2:.2f} (the midpoint) splits them")
    else:
        caught = sum(score < lo - MARGIN for score in off_topic)
        print("NOT separable: some out-of-scope questions score above answerable ones.")
        print(f"keep every answerable question with a {MARGIN} margin: threshold {lo - MARGIN:.2f} "
              f"(filters {caught}/{len(off_topic)} out-of-scope before the LLM)")
    print(f"current config.MIN_RETRIEVAL_SCORE = {config.MIN_RETRIEVAL_SCORE}")


if __name__ == "__main__":
    main()
