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
    passages = retrieve("probation?", "undergraduate", k=5, collection=collection, embed_fn=fake_query_embed, mode="vector")
    assert {p.doc_id for p in passages} == {"ug-catalog", "student-handbook"}


def test_graduate_search_leaves_out_undergraduate_documents(collection):
    passages = retrieve("probation?", "graduate", k=5, collection=collection, embed_fn=fake_query_embed, mode="vector")
    assert {p.doc_id for p in passages} == {"gr-catalog", "student-handbook"}


def test_passage_fields(collection):
    p = retrieve("probation?", "graduate", k=1, collection=collection, embed_fn=fake_query_embed, mode="vector")[0]
    assert p.text.startswith("Rules for")          # title/section header lines removed
    assert p.section == "Probation" and p.url.startswith("https://example.edu/")
    assert p.score == pytest.approx(1.0)           # identical vectors: cosine similarity 1


# ---------------------------------------------------------------- hybrid + rerank (milestone 4)

from src.retrieve import KeywordIndex, rerank, rrf_merge, tokenize  # noqa: E402


def chunk(doc_id: str, n: int, body: str) -> Chunk:
    c = make_chunk(doc_id)
    c.id = f"{doc_id}#sec#{n}"
    c.text = f"Title {doc_id}\nSection\n\n{body}"
    return c


@pytest.fixture
def mixed_collection(tmp_path):
    """Three chunks. The query vector [1, 0] is closest to "close"; only "pass"
    contains the keyword "pass/fail"; "grad" is a graduate chunk."""
    chunks = [chunk("ug-catalog", 0, "Students may add or drop courses in week one."),
              chunk("ug-catalog", 1, "One free elective may be taken on a pass/fail basis."),
              chunk("gr-catalog", 2, "Graduate courses cannot be taken pass/fail.")]
    vectors = {"ug-catalog#sec#0": [1.0, 0.0], "ug-catalog#sec#1": [0.0, 1.0], "gr-catalog#sec#2": [0.6, 0.8]}
    build_index(chunks, tmp_path, embed_fn=lambda texts: [vectors[c.id] for c in chunks])
    return get_client(tmp_path).get_collection(config.COLLECTION_NAME, embedding_function=None)


def query_embed(texts, prefix):
    return [[1.0, 0.0] for _ in texts]


def test_tokenize():
    assert tokenize("MTH 113 (3-0-3) Pass/Fail") == ["mth", "113", "3", "0", "3", "pass", "fail"]


def test_rrf_merge_rewards_passages_both_lists_rank_high():
    assert rrf_merge([["a", "b", "c"], ["b", "c", "a"]], k=60)[0] == "b"   # 1/62+1/61 beats 1/61+1/63
    assert set(rrf_merge([["a"], ["z"]])) == {"a", "z"}                   # either list alone is enough


def test_keyword_index_finds_exact_terms_within_the_level(mixed_collection):
    index = KeywordIndex(mixed_collection)
    hits = [h[0] for h in index.search("pass/fail elective", "undergraduate", 5)]
    assert hits == ["ug-catalog#sec#1"]                        # graduate chunk left out
    assert index.search("zebra", "undergraduate", 5) == []     # no shared word: no hit


def test_vector_mode_misses_what_hybrid_finds(mixed_collection):
    kw = KeywordIndex(mixed_collection)
    args = dict(collection=mixed_collection, embed_fn=query_embed, keyword_index=kw)
    vector = retrieve("pass/fail elective", "undergraduate", k=1, mode="vector", **args)
    hybrid = retrieve("pass/fail elective", "undergraduate", k=2, mode="hybrid", **args)
    assert vector[0].id == "ug-catalog#sec#0"                  # closest vector, wrong topic
    assert "ug-catalog#sec#1" in [p.id for p in hybrid]        # BM25 brings in the right chunk
    bm25_only = [p for p in hybrid if p.id == "ug-catalog#sec#1"][0]
    assert bm25_only.score == pytest.approx(0.0)               # its real cosine similarity, [1,0]·[0,1]


class FakeReranker:
    """Scores a passage by how many times it says "pass"."""
    def predict(self, pairs):
        return [text.count("pass") for _, text in pairs]


def test_rerank_orders_by_cross_encoder_score(mixed_collection):
    kw = KeywordIndex(mixed_collection)
    out = retrieve("pass/fail elective", "undergraduate", k=2, mode="rerank", collection=mixed_collection,
                   embed_fn=query_embed, keyword_index=kw, reranker=FakeReranker())
    assert out[0].id == "ug-catalog#sec#1"


def test_rerank_of_nothing_is_nothing():
    assert rerank("q", [], FakeReranker()) == []


def test_unknown_mode_rejected(mixed_collection):
    with pytest.raises(ValueError):
        retrieve("q", "undergraduate", mode="bm25", collection=mixed_collection, embed_fn=query_embed)
