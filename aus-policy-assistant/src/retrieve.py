"""Retrieval: find the passages most relevant to a question.

Milestone 2 has vector search only. Hybrid search (BM25 + vectors) and the
reranker come in milestone 4.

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

import config
from src.ingest import embed_texts, get_client

LEVELS = ("undergraduate", "graduate")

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


def retrieve(question: str, level: str, k: int = config.TOP_K,
             collection=None, embed_fn=embed_texts) -> list[Passage]:
    """Return the k passages closest to the question for this student level,
    best first. `collection` and `embed_fn` can be replaced in tests."""
    collection = collection or get_collection()
    query_vector = embed_fn([question], prefix="search_query: ")
    result = collection.query(
        query_embeddings=query_vector,
        n_results=k,
        where=level_filter(level),
        include=["documents", "metadatas", "distances"],
    )
    passages = []
    for chunk_id, text, meta, distance in zip(
        result["ids"][0], result["documents"][0], result["metadatas"][0], result["distances"][0]
    ):
        body = text.split("\n\n", 1)[-1]   # drop the "title\nsection" lines added at ingest
        passages.append(Passage(
            id=chunk_id,
            text=body,
            title=meta["title"],
            section=meta["section"],
            url=meta["url"],
            doc_id=meta["doc_id"],
            level=meta["level"],
            score=1 - distance,            # Chroma returns cosine distance
            page=meta.get("page"),
        ))
    return passages
