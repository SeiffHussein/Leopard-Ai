"""Retrieval: find the passages most relevant to a question.

Three modes (config.RETRIEVAL_MODE), compared in the milestone 4 evaluation:
  A "vector":  embedding similarity (nomic-embed-text) in Chroma
  B "hybrid":  BM25 keyword search + vector search, merged with reciprocal
               rank fusion (RRF): a passage ranked high by either search wins
  C "rerank":  the hybrid candidates re-ordered by a cross-encoder, which
               reads the question and each passage together

Every passage's `score` is its cosine similarity to the question in all
three modes (also for passages only BM25 found), so scores stay comparable
and the refusal threshold means the same thing.

Student level: the undergraduate and graduate catalogs contain near-identical
policies, so a search across both often returns the wrong one. Every search
is therefore for one level: "undergraduate" (the default) searches the ug-...
documents plus the documents for everyone; "graduate" searches the gr-...
documents plus the documents for everyone.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from rank_bm25 import BM25Okapi

import config
from src.ingest import embed_texts, get_client

LEVELS = ("undergraduate", "graduate")
MODES = ("vector", "hybrid", "rerank")

# Words that mean the student is asking about graduate study. "graduate" only
# counts as an adjective ("graduate student", "graduate program"): as a verb
# ("can I graduate early?") it is an undergraduate question. "undergraduate"
# and "graduation" don't match. Apostrophes may be straight or curly (’).
GRADUATE_RE = re.compile(
    r"\b(?:"
    r"graduate\s+(?:students?|programs?|programmes?|stud(?:y|ies)|degrees?|courses?|catalog|"
    r"school|assistant(?:ship)?s?|level|admissions?|tuition)"
    r"|grad\s+(?:students?|school|programs?)"
    r"|post-?grad\w*"
    r"|master[’']?s|msc|ms\s+(?:students?|programs?|degrees?)|mba"
    r"|ph\.?\s?d|doctoral|doctorate|dissertation"
    r")\b",
    re.IGNORECASE,
)


@dataclass
class Passage:
    id: str
    text: str        # the chunk body, without its title/section header lines
    title: str       # document title, e.g. "Undergraduate Catalog 2026–27"
    section: str     # heading path, e.g. "Academic Policies and Regulations > ..."
    url: str
    doc_id: str
    level: str       # "undergraduate", "graduate" or "all"
    score: float     # cosine similarity to the question, 0-1 (higher is closer)
    page: int | None = None   # PDF page where the passage's section starts

    @property
    def link(self) -> str:
        """The source URL, opening PDFs at the passage's page (…pdf#page=118)."""
        if self.page and self.url.lower().endswith(".pdf"):
            return f"{self.url}#page={self.page}"
        return self.url


UNDERGRAD_RE = re.compile(r"\b(?:undergrad\w*|bachelor[’']?s?)\b", re.IGNORECASE)


def mentioned_level(question: str) -> str | None:
    """The level a question names: "graduate", "undergraduate", or None."""
    if GRADUATE_RE.search(question):
        return "graduate"
    if UNDERGRAD_RE.search(question):
        return "undergraduate"
    return None


def detect_level(question: str) -> str:
    """The level the question names, else the default (undergraduate)."""
    return mentioned_level(question) or config.DEFAULT_LEVEL


def level_filter(level: str) -> dict:
    """Chroma `where` filter that leaves out the other level's documents."""
    if level not in LEVELS:
        raise ValueError(f"level must be one of {LEVELS}, not {level!r}")
    other = "graduate" if level == "undergraduate" else "undergraduate"
    return {"level": {"$ne": other}}


@lru_cache(maxsize=1)
def get_collection():
    """Open the Chroma collection once and reuse it."""
    return get_client(config.CHROMA_DIR).get_collection(config.COLLECTION_NAME, embedding_function=None)


def to_passage(chunk_id: str, text: str, meta: dict, score: float) -> Passage:
    return Passage(
        id=chunk_id,
        text=text.split("\n\n", 1)[-1],   # drop the "title\nsection" lines added at ingest
        title=meta["title"],
        section=meta["section"],
        url=meta["url"],
        doc_id=meta["doc_id"],
        level=meta["level"],
        score=score,
        page=meta.get("page"),
    )


def vector_search(query_vector: list[float], level: str, n: int, collection) -> list[Passage]:
    """The n chunks closest to the query vector (mode A), best first."""
    result = collection.query(
        query_embeddings=[query_vector],
        n_results=n,
        where=level_filter(level),
        include=["documents", "metadatas", "distances"],
    )
    return [to_passage(i, t, m, 1 - d)                 # Chroma returns cosine distance
            for i, t, m, d in zip(result["ids"][0], result["documents"][0],
                                  result["metadatas"][0], result["distances"][0])]


def tokenize(text: str) -> list[str]:
    """Lowercase words and numbers: "MTH 113 (3-0-3)" -> ["mth", "113", "3", "0", "3"]."""
    return re.findall(r"[a-z0-9]+", text.lower())


class KeywordIndex:
    """BM25 over every chunk's text (title, section and body), built once
    from the Chroma collection. BM25 scores a chunk higher the more of the
    question's rarer words it contains, so exact terms like course codes or
    "pass/fail" are found even when the embedding misses them."""

    def __init__(self, collection):
        data = collection.get(include=["documents", "metadatas"])
        self.ids, self.texts, self.metas = data["ids"], data["documents"], data["metadatas"]
        self.bm25 = BM25Okapi([tokenize(t) for t in self.texts])

    def search(self, question: str, level: str, n: int) -> list[tuple[str, str, dict]]:
        """The n best (id, text, metadata) for this level with a score above 0."""
        other = "graduate" if level == "undergraduate" else "undergraduate"
        scores = self.bm25.get_scores(tokenize(question))
        order = np.argsort(scores)[::-1]
        hits = [i for i in order if scores[i] > 0 and self.metas[i]["level"] != other]
        return [(self.ids[i], self.texts[i], self.metas[i]) for i in hits[:n]]


@lru_cache(maxsize=1)
def get_keyword_index() -> KeywordIndex:
    return KeywordIndex(get_collection())


def cosine_scores(query_vector: list[float], ids: list[str], collection) -> dict[str, float]:
    """Cosine similarity between the query and the stored embeddings of `ids`."""
    if not ids:
        return {}
    data = collection.get(ids=ids, include=["embeddings"])
    q = np.asarray(query_vector) / np.linalg.norm(query_vector)
    return {i: float(np.dot(q, np.asarray(e) / np.linalg.norm(e)))
            for i, e in zip(data["ids"], data["embeddings"])}


def rrf_merge(rankings: list[list[str]], k: int = config.RRF_K) -> list[str]:
    """Reciprocal rank fusion: each list adds 1 / (k + rank) to an id's score
    (rank starting at 1); ids are returned by total score, best first. Only
    ranks count, so BM25 scores and cosine similarities never need to be on
    the same scale."""
    totals: dict[str, float] = {}
    for ranking in rankings:
        for rank, chunk_id in enumerate(ranking, start=1):
            totals[chunk_id] = totals.get(chunk_id, 0.0) + 1 / (k + rank)
    return sorted(totals, key=totals.get, reverse=True)


def hybrid_search(question: str, query_vector: list[float], level: str, n: int,
                  collection, keyword_index) -> list[Passage]:
    """Mode B: fuse the vector and BM25 rankings, return the top n."""
    vector_hits = vector_search(query_vector, level, n, collection)
    keyword_hits = keyword_index.search(question, level, n)
    by_id = {p.id: p for p in vector_hits}
    fused = rrf_merge([[p.id for p in vector_hits], [h[0] for h in keyword_hits]])
    # Passages only BM25 found still need their cosine similarity.
    missing = [h for h in keyword_hits if h[0] not in by_id]
    cosines = cosine_scores(query_vector, [h[0] for h in missing], collection)
    for chunk_id, text, meta in missing:
        by_id[chunk_id] = to_passage(chunk_id, text, meta, cosines[chunk_id])
    return [by_id[i] for i in fused[:n]]


@lru_cache(maxsize=1)
def get_reranker():
    """Load the cross-encoder once (downloads about 90 MB the first time)."""
    from sentence_transformers import CrossEncoder   # imported here: PyTorch is slow to load
    return CrossEncoder(config.RERANK_MODEL)


def rerank(question: str, passages: list[Passage], reranker) -> list[Passage]:
    """Mode C: score each (question, passage) pair with the cross-encoder and
    sort by that score. The passage's section path is included, as at ingest."""
    if not passages:
        return []
    pairs = [(question, f"{p.section}\n{p.text}") for p in passages]
    scores = reranker.predict(pairs)
    order = np.argsort(scores)[::-1]
    return [passages[i] for i in order]


def retrieve(question: str, level: str, k: int = config.TOP_K, mode: str | None = None,
             collection=None, embed_fn=embed_texts, keyword_index=None, reranker=None) -> list[Passage]:
    """Return the k passages for this question and student level, best first,
    using `mode` (default config.RETRIEVAL_MODE). The other arguments can be
    replaced in tests."""
    mode = mode or config.RETRIEVAL_MODE
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, not {mode!r}")
    collection = collection or get_collection()
    query_vector = embed_fn([question], prefix="search_query: ")[0]
    if mode == "vector":
        return vector_search(query_vector, level, k, collection)
    candidates = hybrid_search(question, query_vector, level, config.CANDIDATES,
                               collection, keyword_index or get_keyword_index())
    if mode == "hybrid":
        return candidates[:k]
    return rerank(question, candidates, reranker or get_reranker())[:k]
