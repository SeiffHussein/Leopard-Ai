import pytest

import config
from src.ingest import Chunk, build_index, doc_level, get_client
from src.retrieve import detect_level, level_filter, retrieve


@pytest.mark.parametrize("question, level", [
    ("can I get kicked out for low GPA?", "undergraduate"),
    ("how many times can a master's student be on probation?", "graduate"),
    ("I'm a grad student, can I take leave?", "graduate"),
    ("Is the MBA thesis optional?", "graduate"),
    ("PhD qualifying exam rules", "graduate"),
    ("undergraduate add and drop deadline", "undergraduate"),   # "undergraduate" isn't "graduate"
    ("when is graduation?", "undergraduate"),                   # nor is "graduation"
    ("what GPA do I need to graduate?", "undergraduate"),       # "graduate" as a verb
    ("can I graduate early?", "undergraduate"),
    ("how do I graduate with honors?", "undergraduate"),
    ("Master’s probation rules", "graduate"),                   # curly apostrophe
    ("MSc thesis deadline", "graduate"),
    ("MS student course load", "graduate"),
    ("postgrad tuition", "graduate"),
    ("grad school application", "graduate"),
    ("Ms. Smith's office", "undergraduate"),                    # "Ms." is not "MS student"
])
def test_detect_level(question, level):
    assert detect_level(question) == level


@pytest.mark.parametrize("doc_id, level", [
    ("gr-catalog-2026-27", "graduate"),
    ("ug-catalog-2026-27", "undergraduate"),
    ("student-handbook-2026-27", "all"),
])
def test_doc_level_from_prefix(doc_id, level):
    assert doc_level(doc_id) == level


def test_level_filter_rejects_unknown_level():
    with pytest.raises(ValueError):
        level_filter("postdoc")


def make_chunk(doc_id: str) -> Chunk:
    return Chunk(
        id=f"{doc_id}#probation#0",
        text=f"Title {doc_id}\nProbation\n\nRules for {doc_id}.",
        metadata={"doc_id": doc_id, "level": doc_level(doc_id), "title": f"Title {doc_id}",
                  "url": f"https://example.edu/{doc_id}", "date_accessed": "2026-11-29",
                  "section": "Probation", "chunk_index": 0},
    )


@pytest.fixture
def collection(tmp_path):
    chunks = [make_chunk(d) for d in ["ug-catalog", "gr-catalog", "student-handbook"]]
    build_index(chunks, tmp_path, embed_fn=lambda texts: [[1.0, 0.0, 0.0] for _ in texts])
    return get_client(tmp_path).get_collection(config.COLLECTION_NAME, embedding_function=None)


def fake_query_embed(texts, prefix):
    assert prefix == "search_query: "       # questions use the query prefix
    return [[1.0, 0.0, 0.0] for _ in texts]


def test_undergraduate_search_leaves_out_graduate_documents(collection):
    passages = retrieve("probation?", "undergraduate", k=5, collection=collection, embed_fn=fake_query_embed)
    assert {p.doc_id for p in passages} == {"ug-catalog", "student-handbook"}


def test_graduate_search_leaves_out_undergraduate_documents(collection):
    passages = retrieve("probation?", "graduate", k=5, collection=collection, embed_fn=fake_query_embed)
    assert {p.doc_id for p in passages} == {"gr-catalog", "student-handbook"}


def test_passage_fields(collection):
    p = retrieve("probation?", "graduate", k=1, collection=collection, embed_fn=fake_query_embed)[0]
    assert p.text.startswith("Rules for")          # title/section header lines removed
    assert p.section == "Probation" and p.url.startswith("https://example.edu/")
    assert p.score == pytest.approx(1.0)           # identical vectors: cosine similarity 1
