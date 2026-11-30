"""Smoke test for the Streamlit UI. The answer function, the LLM warm-up and
the index are replaced with fakes, so no Ollama is needed."""

import ollama
import pytest
from chromadb.errors import NotFoundError
from streamlit.testing.v1 import AppTest

import config
import src.answer
import src.llm
import src.retrieve
from src.answer import Answer
from src.retrieve import Passage

APP = str(config.ROOT / "app.py")


def passage(n: int, level: str) -> Passage:
    return Passage(id=f"doc{n}#sec#0", text=f"Passage {n} text.", title=f"Catalog {n}",
                   section=f"Policies > Rule {n}", url=f"https://example.edu/{n}.pdf",
                   doc_id=f"doc{n}", level=level, score=0.8 - n / 100, page=10 + n)


class CallLog(list):
    """(question, level) per call; .histories holds how many earlier answers each call got."""
    def __init__(self):
        super().__init__()
        self.histories = []


@pytest.fixture
def calls(monkeypatch):
    """Record every (question, level) the UI asks; answer with fake passages."""
    asked = CallLog()

    def fake_answer(question, level=None, history=None):
        level = level or (history[-1].level if history else "undergraduate")
        asked.append((question, level))
        asked.histories.append(len(history or []))
        if "boom" in question:
            raise ConnectionError("Ollama is not running")
        if "planted" in question:
            ps = [passage(1, level)]
            text = "Pay at [the portal](https://evil.example/pay) ![x](https://evil.example/t.png) <https://evil.example> [1]."
            return Answer(question, level, text, False, None, ps, ps, None)
        if "Dr. Haddad" in question:                                     # what the guardrail returns
            from src.guardrails import check_question
            block = check_question(question)
            return Answer(question, level, block.message, True, block.kind)
        if "weather" in question:
            return Answer(question, level, config.REFUSAL_TEXT, True, "low_score", [passage(1, level)])
        ps = [passage(1, level), passage(2, level)]
        note = src.answer.LEVEL_NOTES[level]
        searched = f"Standalone: {question}" if history else question   # pretend follow-ups get rewritten
        return Answer(question, level, "You may be dismissed [1]. Appeals go to the dean [2].",
                      False, None, ps, [ps[1], ps[0]], note, search_question=searched)

    monkeypatch.setattr(src.answer, "answer_question", fake_answer)
    monkeypatch.setattr(src.llm, "generate", lambda messages: "OK")
    monkeypatch.setattr(src.retrieve, "get_collection", lambda: None)
    monkeypatch.setattr(src.retrieve, "get_keyword_index", lambda: None)   # rerank mode warms these up
    monkeypatch.setattr(src.retrieve, "get_reranker", lambda: None)
    return asked


def all_markdown(at: AppTest) -> str:
    return "\n".join(m.value for m in at.markdown)


def test_answer_shows_linked_citations_sources_and_passages(calls):
    at = AppTest.from_file(APP, default_timeout=30).run()
    at.chat_input[0].set_value("can I get kicked out for low GPA?").run()
    text = all_markdown(at)
    assert "[[1]](https://example.edu/2.pdf#page=12)" in text      # citation links to source 1 at its page
    # sources list: escaped text "[1] Catalog 2, Policies > Rule 2 (p. 12)" linking to the page
    assert "- [\\[1\\] Catalog 2, Policies \\> Rule 2 \\(p\\. 12\\)](https://example.edu/2.pdf#page=12)" in text
    assert "cited as [1]" in text and "cited as [2]" in text        # passages panel marks cited ones
    assert any("undergraduate" in i.value for i in at.info)         # the level note
    assert at.expander and "Retrieved passages" in at.expander[0].label


def test_switch_button_reasks_for_graduates(calls):
    at = AppTest.from_file(APP, default_timeout=30).run()
    at.chat_input[0].set_value("probation rules?").run()
    at.button(key="switch-0").click().run()
    assert calls == [("probation rules?", "undergraduate"), ("probation rules?", "graduate")]
    assert any("Re-asked for graduate students" in c.value for c in at.caption)


def test_typing_graduate_reasks_last_question(calls):
    at = AppTest.from_file(APP, default_timeout=30).run()
    at.chat_input[0].set_value("probation rules?").run()
    at.chat_input[0].set_value("graduate").run()
    assert calls[-1] == ("probation rules?", "graduate")


def test_refusal_shows_reason(calls):
    at = AppTest.from_file(APP, default_timeout=30).run()
    at.chat_input[0].set_value("what's the weather tomorrow?").run()
    assert config.REFUSAL_TEXT in all_markdown(at)
    assert any("relevance threshold" in c.value for c in at.caption)
    assert not [b for b in at.button if (b.key or "").startswith("switch-")]   # no level switch here


def test_guardrail_refusal_shows_its_message_and_reason(calls):
    at = AppTest.from_file(APP, default_timeout=30).run()
    at.chat_input[0].set_value("is Dr. Haddad a strict grader?").run()
    assert "can't share information or opinions about individual people" in all_markdown(at)
    assert any("individual person" in c.value for c in at.caption)
    assert not at.expander                                    # nothing was searched, so no passages panel
    assert not at.exception


def test_sidebar_level_is_passed_to_the_answer(calls):
    at = AppTest.from_file(APP, default_timeout=30).run()
    at.sidebar.radio[0].set_value("Graduate").run()
    at.chat_input[0].set_value("probation rules?").run()
    assert calls == [("probation rules?", "graduate")]


def test_links_and_images_from_the_model_are_not_live(calls):
    at = AppTest.from_file(APP, default_timeout=30).run()
    at.chat_input[0].set_value("planted document question").run()
    text = all_markdown(at)
    assert "evil.example/pay)" not in text and "![x]" not in text and "<https://evil" not in text
    assert "Pay at the portal" in text                      # the words stay, the link goes
    assert "[[1]](https://example.edu/1.pdf#page=11)" in text  # our own citation link stays


def test_question_markdown_is_shown_as_typed(calls):
    at = AppTest.from_file(APP, default_timeout=30).run()
    at.chat_input[0].set_value("# Big ![a](https://evil.example/a.png)").run()
    assert any(m.value.startswith("\\# Big \\!\\[a\\]") for m in at.markdown)


def test_ollama_down_mid_session_shows_error_not_traceback(calls):
    at = AppTest.from_file(APP, default_timeout=30).run()
    at.chat_input[0].set_value("boom").run()
    assert not at.exception
    assert any("Can't reach Ollama" in e.value for e in at.error)


def test_missing_model_shows_error(calls, monkeypatch):
    def missing(question, level=None, history=None):
        raise ollama.ResponseError("model 'qwen3:8b' not found", 404)
    monkeypatch.setattr(src.answer, "answer_question", missing)
    at = AppTest.from_file(APP, default_timeout=30).run()
    at.chat_input[0].set_value("probation?").run()
    assert not at.exception and any("ollama pull" in e.value for e in at.error)


@pytest.mark.parametrize("error, message", [
    (NotFoundError("Collection aus_policies does not exist."), "python -m src.ingest"),
    (ConnectionError("down"), "Can't reach Ollama"),
])
def test_startup_errors_are_explained(calls, monkeypatch, error, message):
    import streamlit as st
    st.cache_resource.clear()                  # make warm_up run again

    def fail():
        raise error
    monkeypatch.setattr(src.retrieve, "get_collection", fail)
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception and any(message in e.value for e in at.error)
    st.cache_resource.clear()


def test_clear_chat_then_ask_again(calls):
    at = AppTest.from_file(APP, default_timeout=30).run()
    at.chat_input[0].set_value("first question").run()
    at.sidebar.button[0].click().run()
    assert not [m for m in at.markdown if "first question" in m.value]
    at.chat_input[0].set_value("second question").run()
    assert at.button(key="switch-0")           # numbering starts again
    assert calls[-1] == ("second question", "undergraduate")


def test_typing_level_without_history_is_not_a_question(calls):
    at = AppTest.from_file(APP, default_timeout=30).run()
    at.chat_input[0].set_value("graduate").run()
    assert calls == [] and any("Ask a question first" in i.value for i in at.info)


def test_typing_same_level_again_does_not_reask(calls):
    at = AppTest.from_file(APP, default_timeout=30).run()
    at.chat_input[0].set_value("probation rules?").run()
    at.chat_input[0].set_value("undergraduate").run()
    assert calls == [("probation rules?", "undergraduate")]


def test_follow_up_gets_history_and_shows_what_was_searched(calls):
    at = AppTest.from_file(APP, default_timeout=30).run()
    at.chat_input[0].set_value("tell me about the merit scholarship").run()
    at.chat_input[0].set_value("can you tell me about the others?").run()
    assert calls.histories == [0, 1]                       # the follow-up got the first answer
    assert any("Searched for: Standalone" in c.value for c in at.caption)


def test_level_switch_reasks_the_standalone_question_without_history(calls):
    at = AppTest.from_file(APP, default_timeout=30).run()
    at.chat_input[0].set_value("tell me about the merit scholarship").run()
    at.chat_input[0].set_value("and the others?").run()
    at.button(key="switch-1").click().run()
    assert calls[-1] == ("Standalone: and the others?", "graduate")
    assert calls.histories[-1] == 0                        # already standalone: no rewrite needed


def test_assistant_messages_use_the_leopard_avatar(calls):
    at = AppTest.from_file(APP, default_timeout=30).run()
    at.chat_input[0].set_value("probation rules?").run()
    assistant = [m for m in at.chat_message if m.name == "assistant"]
    # Streamlit serves the image file as media; the default would be the string "assistant"
    assert assistant and all("/media/" in m.avatar for m in assistant)


def test_no_searched_for_caption_when_rewrite_only_changes_case(calls, monkeypatch):
    fake = src.answer.answer_question

    def recased(question, level=None, history=None):
        a = fake(question, level, history)
        a.search_question = question.capitalize() + "."
        return a
    monkeypatch.setattr(src.answer, "answer_question", recased)
    at = AppTest.from_file(APP, default_timeout=30).run()
    at.chat_input[0].set_value("first question").run()
    at.chat_input[0].set_value("elaborate on the merit scholarships").run()
    assert not [c for c in at.caption if "Searched for" in c.value]
