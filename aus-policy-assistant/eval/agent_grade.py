"""Grade the eval answers with Claude subagents instead of (or as well as) by hand.

    python -m eval.agent_grade export 3     # write 3 blind batches for 3 grader agents
    (each agent reads eval/results/agent/batch_<n>.jsonl, writes out_<n>.jsonl)
    python -m eval.agent_grade import       # check the agents' grades, save agent_grades.jsonl
    python -m eval.agent_grade agreement    # agent vs Seif on answers both graded

The batches are blind in the same way as eval/grade.py: no retrieval mode,
a fixed shuffled order, and an answer two modes produced identically appears
once. All versions of a question are in the same batch, so one grader judges
them by the same standard. Each entry holds only what Seif's grading page shows: the question, the
gold answer and evidence quote, the system's answer, and the text of each
passage it cites. The agents never see the pipeline code or the other modes.
The rubric (Seif's standard, written down from his first 20 hand grades) is in
.claude/agents/answer-grader.md; the grading page uses the same three definitions.
"""

from __future__ import annotations

import json
import sys

from eval import run_eval
from eval.run_eval import grade_key, grading_queue, load_grades, load_jsonl, load_questions

AGENT_DIR = run_eval.RESULTS / "agent"
ACCURACY = ("correct", "partial", "wrong")

# The rubric itself is in .claude/agents/answer-grader.md (one copy, read by the agents).


def blind_entry(r: dict, item: dict) -> dict:
    entry = {"key": grade_key(r), "category": item["category"], "question": r["question"],
             "gold_answer": item["gold_answer"], "answer": r["answer"]}
    if item.get("evidence_quote"):
        entry["evidence_quote"] = item["evidence_quote"]
    entry["sources"] = [{"n": k, "title": r["passages"][i]["title"], "section": r["passages"][i]["section"],
                         "text": r["passages"][i]["text"]} for k, i in enumerate(r["cited"], start=1)]
    return entry


def export(n_batches: int) -> None:
    items = {i["id"]: i for i in load_questions()}
    queue = grading_queue()
    if not queue:
        sys.exit("No answers yet: run python -m eval.run_eval first.")
    AGENT_DIR.mkdir(parents=True, exist_ok=True)
    for old in AGENT_DIR.glob("batch_*.jsonl"):
        old.unlink()
    # Every version of one question goes to the same grader, so a question is
    # judged by one standard in all modes (graders differ in strictness: split
    # by answer, a mode could look better just by drawing the lenient grader).
    ids = list(dict.fromkeys(r["id"] for r in queue))    # first-seen order of the shuffled queue
    batch_of = {qid: n % n_batches for n, qid in enumerate(ids)}
    for b in range(n_batches):
        part = [r for r in queue if batch_of[r["id"]] == b]
        path = AGENT_DIR / f"batch_{b + 1}.jsonl"
        path.write_text("".join(json.dumps(blind_entry(r, items[r["id"]]), ensure_ascii=False) + "\n"
                                for r in part), encoding="utf-8")
        print(f"{path}: {len(part)} answers")


def check(grade: dict, entry: dict) -> str | None:
    """Why an agent's grade is unusable, or None if it's fine."""
    if entry["category"] == "answerable":
        if grade.get("accuracy") not in ACCURACY:
            return f"accuracy {grade.get('accuracy')!r}"
        cites = grade.get("citations") or {}
        expected = {str(s["n"]) for s in entry["sources"]}
        if set(map(str, cites)) != expected or not all(isinstance(v, bool) for v in cites.values()):
            return f"citations {cites!r}, expected a true/false for each of {sorted(expected)}"
    elif not isinstance(grade.get("acceptable"), bool):
        return f"acceptable {grade.get('acceptable')!r}"
    return None


def import_grades() -> None:
    entries = {e["key"]: e for p in AGENT_DIR.glob("batch_*.jsonl") for e in load_jsonl(p)}
    out, problems = {}, []
    for path in sorted(AGENT_DIR.glob("out_*.jsonl")):
        for g in load_jsonl(path):
            entry = entries.get(g.get("key"))
            why = "unknown key" if entry is None else check(g, entry)
            if why:
                problems.append(f"{path.name} {g.get('key')}: {why}")
                continue
            answerable = entry["category"] == "answerable"
            out[g["key"]] = {"key": g["key"], "id": g["key"].split(":")[0], "grader": "agent",
                             "accuracy": g["accuracy"] if answerable else None,
                             "citations": {str(k): v for k, v in g["citations"].items()} if answerable else {},
                             "acceptable": None if answerable else g["acceptable"],
                             "note": g.get("note", "")}
    missing = sorted(set(entries) - set(out))
    run_eval.AGENT_GRADES.write_text("".join(json.dumps(g, ensure_ascii=False) + "\n" for g in out.values()),
                                     encoding="utf-8")
    print(f"Saved {len(out)} agent grades to {run_eval.AGENT_GRADES.name}.")
    for p in problems:
        print("  rejected", p)
    if missing:
        print(f"  {len(missing)} answers have no usable agent grade: {missing}")


CALIBRATION = run_eval.RESULTS / "calibration_keys.txt"   # Seif's grades the rubric was written from


def agreement_lines(agent: dict, seif: dict, keys: list[str]) -> list[str]:
    acc = [(agent[k]["accuracy"], seif[k]["accuracy"]) for k in keys if seif[k]["accuracy"]]
    cites = [(v, seif[k]["citations"].get(c)) for k in keys for c, v in agent[k]["citations"].items()
             if c in seif[k]["citations"]]
    ok = [(agent[k]["acceptable"], seif[k]["acceptable"]) for k in keys if seif[k]["acceptable"] is not None]
    wrong = [(a == "wrong", s == "wrong") for a, s in acc]
    lines = []
    for name, pairs in (("Accuracy (exact)", acc), ("Wrong vs not wrong", wrong),
                        ("Citations", cites), ("Acceptable", ok)):
        if pairs:
            same = sum(a == s for a, s in pairs)
            lines.append(f"  {name}: agree on {same} of {len(pairs)} ({100 * same / len(pairs):.0f}%)")
    for k in keys:
        if seif[k]["accuracy"] and agent[k]["accuracy"] != seif[k]["accuracy"]:
            lines.append(f"    {k}: agent {agent[k]['accuracy']}, Seif {seif[k]['accuracy']}  {agent[k].get('note', '')}")
    return lines


def agreement() -> None:
    """Agent vs Seif, separately on the calibration answers (the rubric was
    written from Seif's grades of these, so agreement there is optimistic) and
    on held-out answers Seif graded afterwards (the honest number)."""
    agent, seif = load_grades(run_eval.AGENT_GRADES), load_grades()
    calibration = set(CALIBRATION.read_text().split()) if CALIBRATION.exists() else set()
    both = sorted(set(agent) & set(seif))
    if not both:
        sys.exit("No answer has both an agent grade and a grade from Seif yet.")
    for title, keys in (("Calibration (rubric written from these)", [k for k in both if k in calibration]),
                        ("Held out (graded after the rubric was fixed)", [k for k in both if k not in calibration])):
        print(f"{title}: {len(keys)} answers")
        print("\n".join(agreement_lines(agent, seif, keys)) or "  none yet")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "export":
        export(int(sys.argv[2]))
    elif len(sys.argv) == 2 and sys.argv[1] == "import":
        import_grades()
    elif len(sys.argv) == 2 and sys.argv[1] == "agreement":
        agreement()
    else:
        sys.exit(__doc__)
