"""Milestone 2 check: run the 5 hand-written questions through the real
pipeline (Ollama must be running) and say whether each behaves as expected.

    python scripts/check_answers.py

These are not the eval set: they are a quick end-to-end check that the
assistant answers with citations, picks the right student level, and refuses.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.answer import answer_question  # noqa: E402

# (question, expected outcome, document the answer should cite, expected note)
CHECKS = [
    ("can I get kicked out for low GPA?", "answer", "ug-catalog-2026-27", "undergraduate"),
    ("can my friend stay overnight in my dorm room?", "answer", "residential-halls", None),
    ("what GPA does a master's student need to stay off probation?", "answer", "gr-catalog-2026-27", "graduate"),
    ("does AUS offer a pet insurance plan?", "refuse", None, None),
    ("what's the weather tomorrow?", "refuse", None, None),
]


def check(question, expect, doc_prefix, note_level) -> bool:
    a = answer_question(question)
    problems = []
    if expect == "refuse" and not a.refused:
        problems.append("expected a refusal")
    if expect == "answer":
        if a.refused:
            problems.append(f"refused ({a.refusal_reason})")
        elif not any(p.doc_id.startswith(doc_prefix) for p in a.citations):
            problems.append(f"no citation from {doc_prefix}")
        if note_level and (not a.note or note_level not in a.note):
            problems.append(f"missing {note_level} note")
        if not note_level and a.note:
            problems.append("unexpected level note")
    status = "PASS" if not problems else "FAIL: " + "; ".join(problems)
    print(f"\n=== {question}\n{a.text}")
    if a.note:
        print(f"Note: {a.note}")
    print(f"[{status}]  level={a.level}  top score={a.passages[0].score:.3f}  "
          f"refusal={a.refusal_reason}  {a.seconds:.1f}s")
    return not problems


def main() -> None:
    results = [check(*c) for c in CHECKS]
    print(f"\n{sum(results)}/{len(results)} checks passed")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
