"""All project settings in one place. Change values here, not in the code."""

from pathlib import Path

ROOT = Path(__file__).parent

# --- Data ---
RAW_DIR = ROOT / "data" / "raw"
SOURCES_CSV = ROOT / "data" / "sources.csv"

# Documents should be the current editions. Ingest warns about a document
# whose most recent academic year ("2024–2025") is older than this one.
CURRENT_ACADEMIC_YEAR = 2026   # 2026–27

# --- Vector store ---
CHROMA_DIR = ROOT / "chroma"
COLLECTION_NAME = "aus_policies"

# --- Ollama models ---
EMBED_MODEL = "nomic-embed-text"
LLM_MODEL = "qwen3:8b"     # used from milestone 2
# No local LLM judge: eval answers are graded by Claude answer-grader subagents (eval/agent_grade.py).

EMBED_BATCH_SIZE = 32      # texts per Ollama embed call

# --- LLM generation (src/llm.py) ---
LLM_TEMPERATURE = 0        # deterministic: eval results can be reproduced
LLM_SEED = 42              # fixed seed, for the same reason
LLM_NUM_CTX = 8192         # context window in tokens: 5 passages of <=400 words fit easily
LLM_MAX_TOKENS = 600       # cap on answer length

# --- Retrieval (src/retrieve.py) ---
TOP_K = 5                  # passages given to the LLM
# "vector" (A), "hybrid" (B: BM25 + vector, reciprocal rank fusion) or
# "rerank" (C: hybrid, then a cross-encoder re-orders the candidates).
RETRIEVAL_MODE = "rerank"  # vector | hybrid | rerank; rerank won the milestone 4 eval (DECISIONS.md)
CANDIDATES = 20            # results taken from each search before fusing / reranking
RRF_K = 60                 # reciprocal rank fusion constant (the usual default)
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
# Refuse without calling the LLM when the best passage scores below this
# (cosine similarity, 0-1). Provisional value from eval/dev_questions.jsonl;
# see DECISIONS.md. Never tuned on the frozen eval set.
MIN_RETRIEVAL_SCORE = 0.62
# Student level of a document, from its doc_id prefix. Documents with neither
# prefix (handbook, residential halls, IT, buses) apply to everyone.
GRADUATE_DOC_PREFIX = "gr-"
UNDERGRAD_DOC_PREFIX = "ug-"
DEFAULT_LEVEL = "undergraduate"

# --- Answering (src/answer.py) ---
REFUSAL_TEXT = "I don't know based on the AUS documents I have."

# --- Chunking (measured in words) ---
CHUNK_MAX_WORDS = 400      # chunks never cross a section boundary
CHUNK_OVERLAP_WORDS = 50   # overlap between consecutive chunks of the same section

# --- Contact details ---
# The documents are public and their emails/phone numbers are meant to be
# shown to students, so ingestion keeps them (decision 2026-11-29). Set True
# to redact them; the allowlists below then say which contacts to keep.
REDACT_CONTACTS = False

# --- PII redaction (only used when REDACT_CONTACTS is True) ---
# Central office contacts that may stay in the text. Every other email and
# phone number is redacted. Add the real AUS office contacts once the
# documents are in (e.g. the registrar's general address).
ALLOWED_EMAILS: set[str] = set()
ALLOWED_PHONES: set[str] = set()
