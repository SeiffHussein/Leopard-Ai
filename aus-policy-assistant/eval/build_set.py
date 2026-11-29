"""Build the frozen eval set from the drafts.

    python -m eval.build_set review                  # checks + eval/drafts/review.md
    python -m eval.build_set freeze q001 q002 ...    # approved ids -> eval/questions.jsonl

review: automatic checks on every draft item, merged with the answer
checker's verdicts (eval/drafts/check_report.jsonl), written to
eval/drafts/review.md for Seif, flagged items first.

freeze: copies the approved items, in id order, to eval/questions.jsonl and
writes eval/questions.sha256. run_eval refuses to run if the set changes
after that.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import config
from eval.run_eval import CHECKSUM, QUESTIONS, file_sha256, is_relevant, load_jsonl, normalize
from src.retrieve import detect_level, get_collection

DRAFTS = config.ROOT / "eval" / "drafts"
DRAFT = DRAFTS / "questions_draft.jsonl"
CHECK_REPORT = DRAFTS / "check_report.jsonl"
REVIEW = DRAFTS / "review.md"
SOURCE_TEXT = DRAFTS / "source_text"
CATEGORIES = ("answerable", "refuse_out_of_scope", "refuse_not_in_docs", "injection")
FIELDS = ("id", "question", "gold_answer", "gold_doc_ids", "gold_sections", "evidence_quote", "category")


def chunks_by_doc() -> dict[str, list[str]]:
    data = get_collection().get(include=["documents", "metadatas"])
    out: dict[str, list[str]] = {}
    for text, meta in zip(data["documents"], data["metadatas"]):
        out.setdefault(meta["doc_id"], []).append(text)
    return out


def item_problems(item: dict, chunks: dict[str, list[str]], seen: Counter) -> list[str]:
    """Automatic checks. An empty list means the item looks fine."""
    problems = [f"missing field {f}" for f in FIELDS if f not in item]
    if item.get("category") not in CATEGORIES:
        problems.append(f"unknown category {item.get('category')!r}")
    if seen[normalize(item.get("question", ""))] > 1:
        problems.append("duplicate question")
    if item.get("category") != "answerable":
        return problems

    docs, quote = item.get("gold_doc_ids") or [], item.get("evidence_quote", "")
    if not docs or not quote:
        return problems + ["answerable item without gold_doc_ids or evidence_quote"]
    text_files = [SOURCE_TEXT / f"{d}.txt" for d in docs]
    if not any(f.exists() and normalize(quote) in normalize(f.read_text(encoding="utf-8")) for f in text_files):
        problems.append("evidence quote not found in the document text")
    elif not any(is_relevant(c, quote) for d in docs for c in chunks.get(d, [])):
        problems.append("quote is in the document but in no single chunk (crosses a chunk boundary "
                        "or is in text ingestion drops): recall can't count it")
    level = detect_level(item["question"])
    if level == "undergraduate" and any(d.startswith(config.GRADUATE_DOC_PREFIX) for d in docs):
        problems.append("undergraduate question (no graduate words) with a graduate gold document")
    if level == "graduate" and any(d.startswith(config.UNDERGRAD_DOC_PREFIX) for d in docs):
        problems.append("graduate question with an undergraduate gold document")
    return problems


def review() -> None:
    items = load_jsonl(DRAFT)
    checks = {c["id"]: c for c in load_jsonl(CHECK_REPORT)}
    chunks = chunks_by_doc()
    seen = Counter(normalize(i.get("question", "")) for i in items)
    rows = []
    for item in items:
        problems = item_problems(item, chunks, seen)
        check = checks.get(item["id"], {})
        status = check.get("status", "not checked")
        flagged = bool(problems) or status not in ("agree", "skip") or bool(check.get("flags"))
        rows.append((flagged, item, problems, check))

    counts = Counter(i["category"] for i in items)
    lines = [f"# Eval set review ({len(items)} drafts)", "",
             "Categories: " + ", ".join(f"{c} {n}" for c, n in counts.most_common()), "",
             "For each item: approve, fix (say what), or drop. Flagged items first.", ""]
    for flagged, item, problems, check in sorted(rows, key=lambda r: (not r[0], r[1]["id"])):
        mark = "⚠️ FLAGGED" if flagged else "ok"
        page = f", page {item['evidence_page']}" if item.get("evidence_page") else ""
        lines += [f"## {item['id']} · {item['category']} · {mark}", "",
                  f"**Q:** {item['question']}", "",
                  f"**Gold:** {item['gold_answer']}", ""]
        if item["category"] == "answerable":
            lines += [f"**Source:** {', '.join(item['gold_doc_ids'])}{page} · "
                      f"{'; '.join(item.get('gold_sections') or [])}", "",
                      f"**Evidence:** “{item.get('evidence_quote', '')}”", ""]
        if check:
            lines += [f"**Checker:** {check.get('status')}"
                      + (f" · answer: {check['checker_answer']}" if check.get("checker_answer") else "")
                      + (f" · {check['note']}" if check.get("note") else "")
                      + (f" · flags: {check['flags']}" if check.get("flags") else ""), ""]
        if problems:
            lines += ["**Automatic checks:** " + "; ".join(problems), ""]
    REVIEW.write_text("\n".join(lines), encoding="utf-8")
    n_flagged = sum(r[0] for r in rows)
    print(f"{len(items)} drafts, {n_flagged} flagged. Wrote {REVIEW.relative_to(config.ROOT)}")


def freeze(ids: list[str]) -> None:
    if QUESTIONS.exists():
        sys.exit(f"{QUESTIONS.name} already exists: the set is frozen. Delete it only if Seif agrees.")
    items = {i["id"]: i for i in load_jsonl(DRAFT)}
    unknown = [i for i in ids if i not in items]
    if unknown:
        sys.exit(f"unknown ids: {unknown}")
    chosen = [items[i] for i in sorted(set(ids))]
    QUESTIONS.write_text("".join(json.dumps(i, ensure_ascii=False) + "\n" for i in chosen), encoding="utf-8")
    CHECKSUM.write_text(f"{file_sha256(QUESTIONS)}  {QUESTIONS.name}\n")
    counts = Counter(i["category"] for i in chosen)
    print(f"Froze {len(chosen)} items ({dict(counts)}). sha256 {file_sha256(QUESTIONS)}")


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "review":
        review()
    elif len(sys.argv) >= 3 and sys.argv[1] == "freeze":
        freeze(sys.argv[2:])
    else:
        sys.exit(__doc__)
