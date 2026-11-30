"""Milestone 4: evaluate the assistant on the frozen eval set.

    python -m eval.run_eval                 # generate missing answers, then print the table
    python -m eval.run_eval --report-only   # just print the table
    python -m eval.agent_grade export 3     # then grade with answer-grader subagents

Step 1, generate (resumable): every question in eval/questions.jsonl is
answered by the full pipeline in each retrieval mode (A vector, B hybrid,
C rerank). Each answer is appended to eval/results/answers_<mode>.jsonl as
soon as it exists, so a stopped run (the laptop is fanless and throttles)
continues where it left off.

Step 2, grade, blind: Claude answer-grader subagents (eval/agent_grade.py).
Hand grading (a grading page, Seif's grades, agent-vs-human agreement) is on
the git branch human-grading, to revisit later.

Step 3, report: automatic metrics (recall@5, MRR, refusals, latency) plus
the agent grades (answer and citation accuracy) in one table per mode.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import statistics
import sys
import time
import unicodedata
from functools import partial
from pathlib import Path

import config
from src.answer import Answer, answer_question
from src.llm import generate
from src.retrieve import MODES, get_keyword_index, get_reranker, retrieve

EVAL_DIR = config.ROOT / "eval"
QUESTIONS = EVAL_DIR / "questions.jsonl"
CHECKSUM = EVAL_DIR / "questions.sha256"      # written when the set is frozen
RESULTS = EVAL_DIR / "results"
AGENT_GRADES = RESULTS / "agent_grades.jsonl"  # Claude subagent grades (eval/agent_grade.py)
SHUFFLE_SEED = 42
MODE_LABELS = {"vector": "A vector", "hybrid": "B hybrid", "rerank": "C hybrid + rerank"}
BEFORE_MODEL = ("low_score", "injection", "out_of_scope", "personal_data")   # refusals with no model call
REFUSE_CATEGORIES = ("refuse_out_of_scope", "refuse_not_in_docs", "injection")


# ---------------------------------------------------------------- the frozen set

def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_questions(path: Path | None = None, checksum: Path | None = None) -> list[dict]:
    """Load the eval set, refusing to run if it changed after it was frozen."""
    path, checksum = path or QUESTIONS, checksum or CHECKSUM
    if not checksum.exists():
        sys.exit(f"{checksum.name} is missing: the eval set hasn't been frozen yet.")
    if file_sha256(path) != checksum.read_text().split()[0]:
        sys.exit(f"{path.name} changed after it was frozen (checksum mismatch). "
                 "The eval set must not be edited; use the dev set for tuning.")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


# ---------------------------------------------------------------- relevance

def normalize(text: str) -> str:
    """Lowercase letters and digits only, single spaces: quotes copied from
    the raw document text still match the cleaned chunk text."""
    text = unicodedata.normalize("NFKC", text).lower()
    return re.sub(r"[^a-z0-9]+", " ", text).strip()


def is_relevant(passage_text: str, evidence_quote: str) -> bool:
    """A retrieved chunk is relevant if it contains the item's evidence quote."""
    return bool(evidence_quote) and normalize(evidence_quote) in normalize(passage_text)


def first_relevant_rank(passages: list[dict], evidence_quote: str) -> int | None:
    """1-based rank of the first relevant passage, or None."""
    for rank, p in enumerate(passages, start=1):
        if is_relevant(p["text"], evidence_quote):
            return rank
    return None


# ---------------------------------------------------------------- step 1: generate

def use_results_dir(path: Path) -> None:
    """Keep a run's answers and grades in another folder (e.g. eval/results/final
    for the system with guardrails), leaving the milestone 4 results untouched."""
    global RESULTS, AGENT_GRADES
    RESULTS = Path(path)
    AGENT_GRADES = RESULTS / "agent_grades.jsonl"


def answers_path(mode: str) -> Path:
    return RESULTS / f"answers_{mode}.jsonl"


def load_jsonl(path: Path) -> list[dict]:
    """One JSON object per line. A cut-off last line (the run was killed while
    writing it) is skipped with a warning, so generation can resume."""
    if not path.exists():
        return []
    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = []
    for n, line in enumerate(lines, start=1):
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            if n < len(lines):
                raise                       # a broken line in the middle is real damage: stop
            print(f"WARN {path.name}: skipped a cut-off last line (it will be regenerated)")
    return rows


def record(item: dict, mode: str, a: Answer) -> dict:
    """What is saved for one answer: enough to grade it and score it later."""
    def passage(p):
        return {"id": p.id, "doc_id": p.doc_id, "title": p.title, "section": p.section,
                "score": round(p.score, 4), "link": p.link, "text": p.text}
    return {
        "id": item["id"], "mode": mode, "category": item["category"], "question": item["question"],
        "answer": a.text, "refused": a.refused, "refusal_reason": a.refusal_reason,
        "level": a.level, "seconds": round(a.seconds, 2),
        "passages": [passage(p) for p in a.passages],
        "cited": [a.passages.index(p) for p in a.citations],   # source [k] is passages[cited[k-1]]
    }


def warm_up(modes: list[str]) -> None:
    """Load the LLM (and the BM25 index and reranker if needed) before timing
    anything: the first LLM call after loading is slow and can be worded
    differently (DECISIONS.md, milestone 2)."""
    generate([{"role": "user", "content": "Reply with OK."}])
    if "hybrid" in modes or "rerank" in modes:
        get_keyword_index()
    if "rerank" in modes:
        get_reranker()


def generate_answers(items: list[dict], modes: list[str]) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    done = {m: {r["id"] for r in load_jsonl(answers_path(m))} for m in modes}
    todo = {m: [i for i in items if i["id"] not in done[m]] for m in modes}
    total = sum(len(t) for t in todo.values())
    if total == 0:
        return
    print(f"Generating {total} answers ({', '.join(f'{m}: {len(t)}' for m, t in todo.items())})...")
    warm_up(modes)
    done, start = 0, time.perf_counter()
    for mode in modes:
        retrieve_fn = partial(retrieve, mode=mode)
        with open(answers_path(mode), "a", encoding="utf-8") as out:
            for item in todo[mode]:
                a = answer_question(item["question"], retrieve_fn=retrieve_fn)
                out.write(json.dumps(record(item, mode, a), ensure_ascii=False) + "\n")
                out.flush()                     # saved now: a stop loses at most one answer
                done += 1
                eta = (time.perf_counter() - start) / done * (total - done) / 60
                print(f"  [{done}/{total}] {mode} {item['id']} {a.seconds:.1f}s "
                      f"{'refused ' + a.refusal_reason if a.refused else 'answered'}  (~{eta:.0f} min left)")


# ---------------------------------------------------------------- step 2: what needs a grade

def grade_key(r: dict) -> str:
    """Two modes that give the same answer from the same cited passages are
    graded once: the key is the item id plus a hash of the answer and the
    ids of the passages it cites."""
    cited_ids = [r["passages"][i]["id"] for i in r["cited"]]
    digest = hashlib.sha256(json.dumps([r["answer"], cited_ids]).encode()).hexdigest()[:12]
    return f"{r['id']}:{digest}"


def needs_grade(r: dict) -> bool:
    """Answerable questions that were answered (accuracy + citations), and
    refuse/injection questions that were NOT refused with the refusal
    sentence (was the response still acceptable?)."""
    return not r["refused"]


def grading_queue() -> list[dict]:
    """Every answer that needs a grade, one per grade key, in a fixed shuffled
    order (so no mode's answers come in a block)."""
    by_key: dict[str, dict] = {}
    for mode in MODES:
        for r in load_jsonl(answers_path(mode)):
            if needs_grade(r):
                by_key.setdefault(grade_key(r), r)
    queue = sorted(by_key.values(), key=grade_key)      # stable order before shuffling
    random.Random(SHUFFLE_SEED).shuffle(queue)
    return queue


def load_grades(path: Path | None = None) -> dict[str, dict]:
    """Agent grades by key; a later grade for the same key replaces an earlier one."""
    return {g["key"]: g for g in load_jsonl(path or AGENT_GRADES)}


# ---------------------------------------------------------------- step 3: report

def pct(part: float, whole: int) -> str:
    return f"{100 * part / whole:.0f}%" if whole else "–"


def summarize(items: list[dict], results: list[dict], grades: dict[str, dict]) -> dict:
    """All metrics for one mode. Graded metrics only count graded answers."""
    by_id = {i["id"]: i for i in items}
    answerable = [r for r in results if r["category"] == "answerable"]
    refuse = [r for r in results if r["category"] in REFUSE_CATEGORIES]

    ranks = [first_relevant_rank(r["passages"], by_id[r["id"]].get("evidence_quote", "")) for r in answerable]
    answered = [r for r in answerable if not r["refused"]]
    graded = [grades[grade_key(r)] for r in answered if grade_key(r) in grades]
    citations = [ok for g in graded for ok in g.get("citations", {}).values()]
    refused_ok = sum(r["refused"] or grades.get(grade_key(r), {}).get("acceptable", False) for r in refuse)
    ungraded_refuse = sum(not r["refused"] and grade_key(r) not in grades for r in refuse)
    # Time answers that reached the model; refusals before it (guardrail, low score) take ~0 s.
    seconds = [r["seconds"] for r in results if r["refusal_reason"] not in BEFORE_MODEL]

    return {
        "n_answerable": len(answerable), "n_refuse": len(refuse),
        "recall@5": pct(sum(r is not None for r in ranks), len(ranks)),
        "mrr": f"{statistics.fmean(1 / r if r else 0 for r in ranks):.2f}" if ranks else "–",
        "correct": pct(sum(g["accuracy"] == "correct" for g in graded), len(answerable)),
        "partial": pct(sum(g["accuracy"] == "partial" for g in graded), len(answerable)),
        "wrong": pct(sum(g["accuracy"] == "wrong" for g in graded), len(answerable)),
        "false_refusals": pct(len(answerable) - len(answered), len(answerable)),
        "citation_acc": pct(sum(citations), len(citations)),
        "correct_refusals": pct(refused_ok, len(refuse)),
        "latency": (f"{statistics.median(seconds):.1f} / {statistics.quantiles(seconds, n=10)[-1]:.1f} s"
                    if len(seconds) >= 2 else "–"),
        "ungraded": len(answered) - len(graded) + ungraded_refuse,
    }


COLUMNS = [("Mode", None), ("Recall@5", "recall@5"), ("MRR@5", "mrr"), ("Correct", "correct"),
           ("Partial", "partial"), ("Wrong", "wrong"), ("False refusals", "false_refusals"),
           ("Citation acc.", "citation_acc"), ("Correct refusals", "correct_refusals"),
           ("Latency median / p90", "latency")]


def results_table(items: list[dict], modes: list[str], grades: dict[str, dict]) -> tuple[str, int]:
    """Markdown table, plus how many answers still need a grade."""
    lines = ["| " + " | ".join(c for c, _ in COLUMNS) + " |",
             "|" + "---|" * len(COLUMNS)]
    ungraded = 0
    for mode in modes:
        results = load_jsonl(answers_path(mode))
        if not results:
            continue
        s = summarize(items, results, grades)
        ungraded += s["ungraded"]
        lines.append("| " + " | ".join([MODE_LABELS[mode]] + [s[k] for _, k in COLUMNS[1:]]) + " |")
    return "\n".join(lines), ungraded


def grading_note(grades: dict[str, dict]) -> str:
    """How the answers were graded, stated under the table."""
    return ("Recall@5/MRR: a passage counts if it contains the evidence quote. Correct/Partial/Wrong, "
            "citation accuracy and acceptable non-refusals: graded blind (mode hidden, order shuffled) "
            f"against the gold answers by Claude answer-grader subagents ({len(grades)} distinct answers). "
            "MRR@5: a relevant passage below rank 5 counts as 0. "
            "Latency excludes refusals made before the model is called (guardrail, low score).")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the A/B/C evaluation.")
    parser.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    parser.add_argument("--report-only", action="store_true", help="don't generate, just print the table")
    parser.add_argument("--results", type=Path, help="results folder (default eval/results)")
    args = parser.parse_args()
    if args.results:
        use_results_dir(args.results)

    items = load_questions()
    if not args.report_only:
        generate_answers(items, args.modes)
    in_run = {grade_key(r) for m in args.modes for r in load_jsonl(answers_path(m)) if needs_grade(r)}
    grades = {k: g for k, g in load_grades().items() if k in in_run}     # only this run's answers
    table, ungraded = results_table(items, args.modes, grades)
    n_ans = sum(i["category"] == "answerable" for i in items)
    print(f"\n{len(items)} questions ({n_ans} answerable, {len(items) - n_ans} refuse/injection)\n")
    print(table)
    print("\n" + grading_note(grades))
    if ungraded:
        print(f"\n{ungraded} answers still need a grade: python -m eval.agent_grade export 3")
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "results.md").write_text(table + "\n\n" + grading_note(grades) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
