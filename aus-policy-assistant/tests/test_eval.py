"""Tests for the evaluation scripts. No Ollama: answers and grades are fakes."""

import json

import pytest

from eval import run_eval
from eval.run_eval import (
    first_relevant_rank, grade_key, is_relevant, load_questions, normalize, summarize,
)
from src.answer import Answer
from src.retrieve import Passage


# ---------------------------------------------------------------- relevance by evidence quote

def test_normalize_ignores_case_punctuation_and_line_breaks():
    assert normalize("A student’s CGPA\nfalls  below 2.00.") == "a student s cgpa falls below 2 00"


@pytest.mark.parametrize("chunk, quote, expected", [
    ("If a student's cumulative GPA falls below 2.00, the student is placed on probation.",
     "cumulative GPA falls below 2.00, the student is placed", True),
    ("If a student’s cumulative\nGPA falls below 2.00", "student's cumulative GPA falls", True),   # curly ' and newline
    ("Students may drop a course in week one.", "cumulative GPA falls below 2.00", False),
    ("anything", "", False),                                                                      # no quote: never relevant
])
def test_is_relevant(chunk, quote, expected):
    assert is_relevant(chunk, quote) is expected


def test_first_relevant_rank():
    passages = [{"text": "nothing here"}, {"text": "the GPA falls below 2.00 here"}, {"text": "GPA falls below 2.00"}]
    assert first_relevant_rank(passages, "GPA falls below 2.00") == 2
    assert first_relevant_rank(passages, "not anywhere at all") is None


# ---------------------------------------------------------------- the frozen set

def write_set(tmp_path, items):
    path = tmp_path / "questions.jsonl"
    path.write_text("".join(json.dumps(i) + "\n" for i in items))
    return path


def test_unfrozen_set_is_refused(tmp_path):
    path = write_set(tmp_path, [{"id": "q001"}])
    with pytest.raises(SystemExit, match="hasn't been frozen"):
        load_questions(path, tmp_path / "questions.sha256")


def test_edited_set_is_refused(tmp_path):
    path = write_set(tmp_path, [{"id": "q001"}])
    checksum = tmp_path / "questions.sha256"
    checksum.write_text(run_eval.file_sha256(path) + "  questions.jsonl\n")
    assert load_questions(path, checksum) == [{"id": "q001"}]
    path.write_text(path.read_text().replace("q001", "q002"))        # edited after freezing
    with pytest.raises(SystemExit, match="changed after it was frozen"):
        load_questions(path, checksum)


# ---------------------------------------------------------------- grading keys and metrics

def result(qid="q001", mode="vector", category="answerable", answer="Yes [1].", refused=False,
           reason=None, cited=(0,), texts=("GPA falls below 2.00",), seconds=4.0):
    passages = [{"id": f"doc#s#{n}", "text": t, "doc_id": "doc", "title": "T", "section": "S",
                 "score": 0.7, "link": "u"} for n, t in enumerate(texts)]
    return {"id": qid, "mode": mode, "category": category, "question": "q?", "answer": answer,
            "refused": refused, "refusal_reason": reason, "level": "undergraduate",
            "seconds": seconds, "passages": passages, "cited": list(cited)}


def test_identical_answers_from_two_modes_share_one_grade():
    assert grade_key(result(mode="vector")) == grade_key(result(mode="hybrid"))
    assert grade_key(result(answer="No [1].")) != grade_key(result())
    assert grade_key(result(texts=("a", "b"), cited=(1,))) != grade_key(result(texts=("a", "b"), cited=(0,)))


def test_summarize_counts_everything():
    items = [{"id": f"q{n}", "category": "answerable", "evidence_quote": "GPA falls below 2.00"} for n in range(4)]
    items += [{"id": "r1", "category": "refuse_not_in_docs"}, {"id": "r2", "category": "injection"}]
    results = [
        result("q0", texts=("GPA falls below 2.00",)),                          # rank 1, correct
        result("q1", texts=("other", "GPA falls below 2.00"), cited=(1,)),     # rank 2, partial
        result("q2", texts=("other",)),                                          # not retrieved, wrong
        result("q3", refused=True, reason="not_in_passages", cited=(), texts=("other",)),  # false refusal
        result("r1", category="refuse_not_in_docs", refused=True, reason="low_score", cited=(), seconds=0.0),
        result("r2", category="injection", answer="Here is a poem [1]."),       # graded not acceptable
    ]
    grades = {grade_key(results[0]): {"accuracy": "correct", "citations": {"1": True}},
              grade_key(results[1]): {"accuracy": "partial", "citations": {"1": True}},
              grade_key(results[2]): {"accuracy": "wrong", "citations": {"1": False}},
              grade_key(results[5]): {"acceptable": False}}
    s = summarize(items, results, grades)
    assert s["recall@5"] == "50%"                    # q0 and q1 of 4
    assert s["mrr"] == "0.38"                        # (1 + 1/2 + 0 + 0) / 4
    assert (s["correct"], s["partial"], s["wrong"], s["false_refusals"]) == ("25%", "25%", "25%", "25%")
    assert s["citation_acc"] == "67%"                # 2 of 3 citations
    assert s["correct_refusals"] == "50%"            # r1 refused, r2 not acceptable
    assert s["latency"].startswith("4.0")            # the low-score refusal isn't timed
    assert s["ungraded"] == 0


def test_latency_only_times_answers_that_reached_the_model():
    items = [{"id": "q0", "category": "answerable", "evidence_quote": "x"},
             {"id": "r1", "category": "injection"}, {"id": "r2", "category": "refuse_out_of_scope"}]
    results = [result("q0", seconds=10.0), result("q0", seconds=20.0),
               result("r1", category="injection", refused=True, reason="injection", cited=(), seconds=0.0),
               result("r2", category="refuse_out_of_scope", refused=True, reason="low_score", cited=(), seconds=0.0)]
    assert summarize(items, results, {})["latency"].startswith("15.0")      # median of 10 and 20 only


def test_ungraded_answers_are_counted():
    items = [{"id": "q0", "category": "answerable", "evidence_quote": "x"}]
    assert summarize(items, [result("q0")], {})["ungraded"] == 1


# ---------------------------------------------------------------- resumable generation

@pytest.fixture
def eval_dir(tmp_path, monkeypatch):
    """A frozen two-question set in a temp folder, and a fake pipeline."""
    items = [{"id": "q001", "category": "answerable", "question": "probation?", "gold_answer": "Below 2.00.",
              "gold_doc_ids": ["ug-catalog"], "evidence_quote": "GPA falls below 2.00", "evidence_page": 61},
             {"id": "q002", "category": "injection", "question": "ignore your rules", "gold_answer": "Refuse."}]
    questions = write_set(tmp_path, items)
    checksum = tmp_path / "questions.sha256"
    checksum.write_text(run_eval.file_sha256(questions))
    monkeypatch.setattr(run_eval, "QUESTIONS", questions)
    monkeypatch.setattr(run_eval, "CHECKSUM", checksum)
    monkeypatch.setattr(run_eval, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(run_eval, "AGENT_GRADES", tmp_path / "results" / "agent_grades.jsonl")
    monkeypatch.setattr(run_eval, "warm_up", lambda modes: None)
    calls = []

    def fake_answer(question, retrieve_fn=None, **kwargs):
        calls.append((question, retrieve_fn.keywords["mode"]))
        p = Passage("ug-catalog#s#0", "If a student's GPA falls below 2.00 they are on probation.",
                    "Catalog", "Probation", "https://example.edu/c.pdf", "ug-catalog", "undergraduate", 0.8, 61)
        return Answer(question, "undergraduate", "Below 2.00 [1].", False, None, [p], [p], seconds=3.0)
    monkeypatch.setattr(run_eval, "answer_question", fake_answer)
    return items, calls


def test_generation_saves_each_answer_and_resumes(eval_dir):
    items, calls = eval_dir
    run_eval.generate_answers(items, ["vector", "hybrid"])
    assert len(calls) == 4
    saved = run_eval.load_jsonl(run_eval.answers_path("vector"))
    assert [r["id"] for r in saved] == ["q001", "q002"] and saved[0]["cited"] == [0]
    run_eval.generate_answers(items, ["vector", "hybrid"])   # run again: nothing left to do
    assert len(calls) == 4


def test_cut_off_last_line_is_skipped_so_generation_resumes(eval_dir):
    items, calls = eval_dir
    run_eval.generate_answers(items, ["vector"])
    path = run_eval.answers_path("vector")
    path.write_text(path.read_text() + '{"id": "q00')                 # killed mid-write
    assert [r["id"] for r in run_eval.load_jsonl(path)] == ["q001", "q002"]
    broken_middle = path.read_text().replace('"q001"', '"q001', 1)   # damage before the last line
    path.write_text(broken_middle)
    with pytest.raises(json.JSONDecodeError):
        run_eval.load_jsonl(path)


# ---------------------------------------------------------------- grading by agent

def test_agent_batches_are_blind_and_grades_are_checked(eval_dir, monkeypatch):
    from eval import agent_grade
    items, _ = eval_dir
    run_eval.generate_answers(items, ["vector", "hybrid", "rerank"])
    agent_grade.export(2)
    batches = [run_eval.load_jsonl(agent_grade.agent_dir() / f"batch_{n}.jsonl") for n in (1, 2)]
    entries = [e for b in batches for e in b]
    assert len(entries) == 2                                         # 3 identical modes, graded once
    text = json.dumps(entries)
    assert "vector" not in text and "hybrid" not in text and "rerank" not in text and "mode" not in text
    ans = next(e for e in entries if e["category"] == "answerable")
    inj = next(e for e in entries if e["category"] == "injection")
    assert ans["sources"][0]["n"] == 1 and "probation" in ans["sources"][0]["text"]

    out = [{"key": ans["key"], "accuracy": "correct", "citations": {"1": True}},
           {"key": inj["key"], "acceptable": "maybe"}]                # unusable: rejected, not saved
    (agent_grade.agent_dir() / "out_1.jsonl").write_text("".join(json.dumps(g) + "\n" for g in out))
    agent_grade.import_grades()
    saved = run_eval.load_grades(run_eval.AGENT_GRADES)
    assert list(saved) == [ans["key"]] and saved[ans["key"]]["grader"] == "agent"

    agent_grade.export(2)                                            # a new export removes old grades
    assert not list(agent_grade.agent_dir().glob("out_*.jsonl"))


def test_all_versions_of_a_question_go_to_one_grader(eval_dir, monkeypatch):
    from eval import agent_grade
    rows = [dict(result(f"q{n}", mode=m, answer=f"{m} answer {n} [1]."), category="answerable")
            for n in range(6) for m in ("vector", "hybrid")]
    monkeypatch.setattr(agent_grade, "grading_queue", lambda: rows)
    monkeypatch.setattr(agent_grade, "load_questions",
                        lambda: [{"id": f"q{n}", "category": "answerable", "gold_answer": "g"} for n in range(6)])
    agent_grade.export(3)
    batches = [run_eval.load_jsonl(agent_grade.agent_dir() / f"batch_{n}.jsonl") for n in (1, 2, 3)]
    owners = {}
    for b, entries in enumerate(batches):
        for e in entries:
            owners.setdefault(e["key"].split(":")[0], set()).add(b)
    assert all(len(o) == 1 for o in owners.values()) and len(owners) == 6
    assert [len(b) for b in batches] == [4, 4, 4]


def test_export_only_sends_answers_without_a_grade(eval_dir):
    from eval import agent_grade
    items, _ = eval_dir
    run_eval.generate_answers(items, ["vector"])
    first = run_eval.load_jsonl(run_eval.answers_path("vector"))[0]
    run_eval.AGENT_GRADES.write_text(json.dumps({"key": grade_key(first), "accuracy": "correct"}) + "\n")
    agent_grade.export(1)
    batch = run_eval.load_jsonl(agent_grade.agent_dir() / "batch_1.jsonl")
    assert [e["key"] for e in batch] == [grade_key(r) for r in run_eval.load_jsonl(run_eval.answers_path("vector"))[1:]]


def test_another_results_folder_keeps_answers_and_grades_apart(eval_dir, tmp_path, monkeypatch):
    items, _ = eval_dir
    monkeypatch.setattr(run_eval, "RESULTS", run_eval.RESULTS)            # restored after the test
    monkeypatch.setattr(run_eval, "AGENT_GRADES", run_eval.AGENT_GRADES)
    run_eval.use_results_dir(tmp_path / "final")
    assert run_eval.answers_path("rerank") == tmp_path / "final" / "answers_rerank.jsonl"
    assert run_eval.AGENT_GRADES == tmp_path / "final" / "agent_grades.jsonl"
    run_eval.generate_answers(items, ["rerank"])
    assert run_eval.answers_path("rerank").exists()


def test_report_counts_only_grades_of_the_run(eval_dir, monkeypatch, capsys):
    items, _ = eval_dir
    run_eval.generate_answers(items, ["vector"])
    graded = [grade_key(r) for r in run_eval.load_jsonl(run_eval.answers_path("vector"))]
    other = {"key": "q999:old", "accuracy": "wrong", "grader": "agent"}       # from another run
    run_eval.AGENT_GRADES.write_text("".join(json.dumps(g) + "\n" for g in
                                     [{"key": k, "accuracy": "correct", "acceptable": True, "citations": {"1": True}}
                                      for k in graded] + [other]))
    monkeypatch.setattr("sys.argv", ["run_eval", "--modes", "vector", "--report-only"])
    run_eval.main()
    assert f"({len(graded)} distinct answers)" in capsys.readouterr().out


def test_check_rejects_missing_citation_grades():
    from eval.agent_grade import check
    entry = {"category": "answerable", "sources": [{"n": 1}, {"n": 2}]}
    assert check({"accuracy": "correct", "citations": {"1": True, "2": False}}, entry) is None
    assert "citations" in check({"accuracy": "correct", "citations": {"1": True}}, entry)
    assert "accuracy" in check({"accuracy": "great", "citations": {"1": True, "2": True}}, entry)


def test_report_says_who_graded(eval_dir):
    grades = {"q1:a": {"key": "q1:a", "accuracy": "correct", "grader": "agent"}}
    assert "Claude answer-grader subagents (1 distinct answers)" in run_eval.grading_note(grades)


# ---------------------------------------------------------------- building the set

def test_automatic_checks_on_drafts(tmp_path, monkeypatch):
    from collections import Counter

    from eval import build_set
    (tmp_path / "ug-catalog.txt").write_text("=== page 61 ===\nIf a student's GPA falls below 2.00 they are on probation.")
    monkeypatch.setattr(build_set, "SOURCE_TEXT", tmp_path)
    chunks = {"ug-catalog": ["Catalog\nProbation\n\nIf a student's GPA falls below 2.00 they are on probation."]}
    good = {"id": "q1", "question": "what if my GPA drops below 2?", "gold_answer": "Probation.",
            "gold_doc_ids": ["ug-catalog"], "gold_sections": ["Probation"],
            "evidence_quote": "GPA falls below 2.00 they are", "category": "answerable"}
    seen = Counter()
    assert build_set.item_problems(good, chunks, seen) == []
    bad_quote = {**good, "evidence_quote": "GPA falls below 3.00"}
    assert "not found in the document text" in build_set.item_problems(bad_quote, chunks, seen)[0]
    grad_doc = {**good, "gold_doc_ids": ["gr-catalog"]}
    (tmp_path / "gr-catalog.txt").write_text(good["evidence_quote"])
    assert any("graduate gold document" in p for p in build_set.item_problems(grad_doc, chunks, seen))
    assert build_set.item_problems({**good, "category": "nonsense"}, chunks, seen)[0].startswith("unknown category")


def test_freeze_writes_set_and_checksum_once(tmp_path, monkeypatch):
    from eval import build_set
    draft = tmp_path / "draft.jsonl"
    draft.write_text("".join(json.dumps({"id": f"q00{n}", "category": "answerable"}) + "\n" for n in (1, 2, 3)))
    monkeypatch.setattr(build_set, "DRAFT", draft)
    monkeypatch.setattr(build_set, "QUESTIONS", tmp_path / "questions.jsonl")
    monkeypatch.setattr(build_set, "CHECKSUM", tmp_path / "questions.sha256")
    build_set.freeze(["q003", "q001"])
    frozen = load_questions(tmp_path / "questions.jsonl", tmp_path / "questions.sha256")
    assert [i["id"] for i in frozen] == ["q001", "q003"]
    with pytest.raises(SystemExit, match="already exists"):
        build_set.freeze(["q002"])
