"""Grade the eval answers with Claude subagents (answer-grader).

    python -m eval.agent_grade export 3     # write 3 blind batches for 3 grader agents
    (each agent reads eval/results/agent/batch_<n>.jsonl, writes out_<n>.jsonl)
    python -m eval.agent_grade import       # check the agents' grades, save agent_grades.jsonl
    (add --results eval/results/final to work on another results folder)

The batches are blind: no retrieval mode,
a fixed shuffled order, and an answer two modes produced identically appears
once. All versions of a question are in the same batch, so one grader judges
them by the same standard. (export only sends answers with no grade yet; when
only some versions of a question are new, those can reach a different grader
than the earlier ones did.) Each entry holds only what a grader needs: the question, the gold answer
and evidence quote, the system's answer, and the text of each passage it
cites. The agents never see the pipeline code or the other modes.
The rubric (Seif's standard, written down from his first 20 hand grades) is in
.claude/agents/answer-grader.md.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from eval import run_eval
from eval.run_eval import grade_key, grading_queue, load_jsonl, load_questions


def agent_dir() -> Path:
    """Batches and the agents' output files, inside the current results folder."""
    return run_eval.RESULTS / "agent"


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
    graded = run_eval.load_grades()
    queue = [r for r in grading_queue() if grade_key(r) not in graded]    # only answers with no grade yet
    if not queue:
        sys.exit("Nothing to grade: no answers yet, or every answer already has a grade.")
    agent_dir().mkdir(parents=True, exist_ok=True)
    for old in [*agent_dir().glob("batch_*.jsonl"), *agent_dir().glob("out_*.jsonl")]:
        old.unlink()                # old grades must never be imported against new batches
    # Every version of one question goes to the same grader, so a question is
    # judged by one standard in all modes (graders differ in strictness: split
    # by answer, a mode could look better just by drawing the lenient grader).
    ids = list(dict.fromkeys(r["id"] for r in queue))    # first-seen order of the shuffled queue
    batch_of = {qid: n % n_batches for n, qid in enumerate(ids)}
    for b in range(n_batches):
        part = [r for r in queue if batch_of[r["id"]] == b]
        path = agent_dir() / f"batch_{b + 1}.jsonl"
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
    entries = {e["key"]: e for p in agent_dir().glob("batch_*.jsonl") for e in load_jsonl(p)}
    out, problems = {}, []
    for path in sorted(agent_dir().glob("out_*.jsonl")):
        for g in load_jsonl(path):
            entry = entries.get(g.get("key"))
            why = "unknown key" if entry is None else check(g, entry)
            if why:
                problems.append(f"{path.name} {g.get('key')}: {why}")
                continue
            if g["key"] in out:
                problems.append(f"{path.name} {g['key']}: graded twice, kept this later grade")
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


if __name__ == "__main__":
    if "--results" in sys.argv:                       # --results eval/results/final
        i = sys.argv.index("--results")
        run_eval.use_results_dir(Path(sys.argv[i + 1]))
        del sys.argv[i:i + 2]
    if len(sys.argv) == 3 and sys.argv[1] == "export":
        export(int(sys.argv[2]))
    elif len(sys.argv) == 2 and sys.argv[1] == "import":
        import_grades()
    else:
        sys.exit(__doc__)
