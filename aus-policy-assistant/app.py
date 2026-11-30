"""AUS Policy Assistant: the web UI.

    streamlit run app.py

A chat where every answer shows numbered citations that link to the source
(PDFs open at the right page), a numbered sources list, the undergraduate /
graduate note with a button to re-ask for the other level, and a panel with
every retrieved passage and its score. All answering logic is in
src/answer.py; this file only displays it.
"""

import re

import ollama
import streamlit as st
from chromadb.errors import NotFoundError

import config
from src.guardrails import MESSAGES as GUARDRAIL_KINDS
from src import answer as answering
from src.answer import Answer, link_citations, source_line
from src.llm import generate
from src.retrieve import LEVELS, get_collection, get_keyword_index, get_reranker
from src.rewrite import same_text

REFUSAL_REASONS = {
    "low_score": (f"No passage scored above the relevance threshold ({config.MIN_RETRIEVAL_SCORE}), "
                  "so the question was not sent to the model."),
    "not_in_passages": "The retrieved passages don't contain the answer.",
    "no_citations": "The model's answer cited no passage, so it can't be shown to come from the documents.",
    "injection": "Blocked by the input guardrail: the question tries to change the assistant's instructions.",
    "out_of_scope": "Blocked by the input guardrail: the request isn't about AUS policy.",
    "personal_data": "Blocked by the input guardrail: the question is about an individual person.",
}
# The assistant's picture: the AUS Leopards mascot (assets/leopard_avatar.png,
# cropped from Seif's photo). Falls back to Streamlit's default icon if missing.
AVATAR_PATH = config.ROOT / "assets" / "leopard_avatar.png"
AVATAR = str(AVATAR_PATH) if AVATAR_PATH.exists() else None

LEVEL_CHOICES = {
    "Auto": None,                      # undergraduate unless the question mentions graduate study
    "Undergraduate": "undergraduate",
    "Graduate": "graduate",
}


@st.cache_resource(show_spinner=False)
def warm_up() -> bool:
    """Load the model and the index once per server start, so the first
    question isn't the slow one (the first call after loading is ~20 s)."""
    get_collection()
    if config.RETRIEVAL_MODE in ("hybrid", "rerank"):
        get_keyword_index()                 # BM25 over all chunks, built once
    if config.RETRIEVAL_MODE == "rerank":
        get_reranker()                      # loads PyTorch and the cross-encoder (~20 s the first time)
    generate([{"role": "user", "content": "Reply with OK."}])
    return True


# ---------------------------------------------------------------- safe Markdown
#
# Everything is shown with st.markdown, so text we didn't write must not be
# able to add links, images or formatting. Raw HTML is already off
# (Streamlit's default), but Markdown links and images are not: a planted
# document could make the model print ![x](https://tracker) (an image the
# browser fetches with no click) or a fake "official" link.

MD_SPECIALS_RE = re.compile(r"([\\`*_{}\[\]()#+\-.!|~$<>:])")
MD_LINK_RE = re.compile(r"!?\[([^\]]*)\]\([^)]*\)")     # [text](url) and ![alt](url)
AUTOLINK_RE = re.compile(r"<(https?://[^>\s]+)>")         # <https://...>


def plain(text: str) -> str:
    """For questions, titles and section names: show every character as
    typed (no headings, links, images, maths or colour directives)."""
    return MD_SPECIALS_RE.sub(r"\\\1", text)


def safe_answer(text: str) -> str:
    """For the model's answer: keep simple formatting (bold, lists) but turn
    links and images into their plain text, and stop $…$ maths and ~strike~.
    Our own [k] citation links are added after this."""
    text = AUTOLINK_RE.sub(r"\1", text)
    text = MD_LINK_RE.sub(r"\1", text)
    return re.sub(r"([$~])", r"\\\1", text)


def ollama_message(e: Exception) -> str:
    if isinstance(e, ConnectionError):
        return "Can't reach Ollama. Start it (open the Ollama app or run `ollama serve`), then try again."
    return f"Ollama error: {e}. If a model is missing, run `ollama pull {config.LLM_MODEL}`."


def switch_level(turn: int, level: str) -> None:
    """Button callback: re-ask chat turn number `turn` for the other level."""
    st.session_state.pending = (turn, level)


def show_answer(a: Answer, key: int) -> None:
    if a.refused:
        st.markdown(a.text)
        st.caption(REFUSAL_REASONS[a.refusal_reason])
    else:
        st.markdown(link_citations(safe_answer(a.text), a.citations))
        sources = [f"- [{plain(source_line(k, p))}]({p.link})" for k, p in enumerate(a.citations, start=1)]
        st.markdown("**Sources**\n" + "\n".join(sources))

    if a.note:
        st.info(a.note)
    # Offer the other level when the answer is level-specific, or when this
    # level's documents didn't contain the answer (the other level's might).
    # Not for a low-score refusal: an off-topic question won't improve.
    if a.note or a.refusal_reason == "not_in_passages":
        other = "graduate" if a.level == "undergraduate" else "undergraduate"
        st.button(f"Answer for {other} students instead", key=f"switch-{key}",
                  on_click=switch_level, args=(key, other))

    if a.refusal_reason in GUARDRAIL_KINDS:          # blocked before any search: nothing to show
        st.caption(f"{a.seconds:.1f} s")
        return
    with st.expander(f"Retrieved passages ({len(a.passages)}, {a.level} documents)"):
        st.caption(f"Cosine similarity to the question, 0–1. The threshold is "
                   f"{config.MIN_RETRIEVAL_SCORE}: below it the question is refused without the model.")
        for n, p in enumerate(a.passages, start=1):
            cited = f" · **cited as [{a.citations.index(p) + 1}]**" if p in a.citations else ""
            st.markdown(f"**{n}. {plain(p.title)}** · {plain(p.section)}  \n"
                        f"score {p.score:.3f}{cited} · [open source]({p.link})")
            st.progress(min(max(p.score, 0.0), 1.0))
            st.text(p.text)
    st.caption(f"{a.seconds:.1f} s · {a.level} documents")


def ask(question: str, level: str | None, history: list[Answer]) -> Answer | None:
    try:
        with st.spinner("Searching the AUS documents…"):
            return answering.answer_question(question, level, history)
    except (ConnectionError, ollama.ResponseError) as e:
        st.error(ollama_message(e))
    return None


# ---------------------------------------------------------------- page

st.set_page_config(page_title="AUS Policy Assistant", page_icon=AVATAR or "📘")
st.title("AUS Policy Assistant")
st.caption("Answers questions about American University of Sharjah policies from the public "
           "catalogs, handbook and service pages, with sources. It says so when the documents "
           "don't cover a question.")

with st.sidebar:
    level_label = st.radio("Student level", list(LEVEL_CHOICES),
                           help="Auto answers for undergraduates unless your question mentions "
                                "graduate study (master's, PhD, MBA…); follow-ups keep the level of "
                                "the previous answer. Undergraduate or Graduate fixes the level for "
                                "every question.")
    if st.button("Clear chat"):
        st.session_state.history = []
    st.caption(f"Model: {config.LLM_MODEL} · top {config.TOP_K} passages · "
               f"threshold {config.MIN_RETRIEVAL_SCORE}")

try:
    with st.spinner("Loading the model…"):
        warm_up()
except NotFoundError:
    st.error("No search index yet. Run `python -m src.ingest` in the project folder, then reload this page.")
    st.stop()
except (ConnectionError, ollama.ResponseError) as e:
    st.error(ollama_message(e))
    st.stop()

def show_question(question: str, searched: str, switched_to: str | None) -> None:
    st.markdown(plain(question))
    if switched_to:
        st.caption(f"Re-asked for {switched_to} students")
    if searched and not same_text(searched, question):   # not for a change of case or "." only
        st.caption(f"Searched for: {plain(searched)}")   # the standalone rewrite of a follow-up


# Each turn: {"question": what the user typed, "answer": Answer, "switched": bool}
history: list[dict] = st.session_state.setdefault("history", [])
for i, turn in enumerate(history):
    a = turn["answer"]
    with st.chat_message("user"):
        show_question(turn["question"], a.search_question or a.question, a.level if turn["switched"] else None)
    with st.chat_message("assistant", avatar=AVATAR):
        show_answer(a, key=i)

typed = (st.chat_input("Ask about AUS policies…") or "").strip()
pending = st.session_state.pop("pending", None)
# What to ask: the text shown in the chat, the text given to answer_question,
# the level, and the earlier answers (empty for a re-ask: its question is
# already standalone, so it needs no rewrite).
question = to_ask = None
level, earlier, switched = LEVEL_CHOICES[level_label], [t["answer"] for t in history], False
if pending:
    turn, level = pending
    question = history[turn]["question"]
    to_ask = history[turn]["answer"].search_question or question
    earlier, switched = [], True
elif typed.lower() in LEVELS:
    # Typing "graduate" or "undergraduate" re-asks the last question, as in the CLI.
    if not history:
        st.info(f'Ask a question first, then type "{typed.lower()}" to re-ask it for that level.')
    elif history[-1]["answer"].level == typed.lower():
        st.info(f"The last answer is already for {typed.lower()} students.")
    else:
        question = history[-1]["question"]
        to_ask = history[-1]["answer"].search_question or question
        level, earlier, switched = typed.lower(), [], True
elif typed:
    question = to_ask = typed

if question:
    # The question shows at once; after answering it is drawn again with "Searched for".
    user_box = st.chat_message("user").empty()
    with user_box.container():
        show_question(question, question, level if switched else None)
    with st.chat_message("assistant", avatar=AVATAR):
        result = ask(to_ask, level, earlier)
        if result:
            history.append({"question": question, "answer": result, "switched": switched})
            show_answer(result, key=len(history) - 1)
    with user_box.container():
        show_question(question, result.search_question if result else to_ask, level if switched else None)
