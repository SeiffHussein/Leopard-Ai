"""All project settings in one place. Change values here, not in the code."""

from pathlib import Path

ROOT = Path(__file__).parent

# --- Data ---
RAW_DIR = ROOT / "data" / "raw"
SOURCES_CSV = ROOT / "data" / "sources.csv"

# --- Vector store ---
CHROMA_DIR = ROOT / "chroma"
COLLECTION_NAME = "aus_policies"

# --- Ollama models ---
EMBED_MODEL = "nomic-embed-text"
LLM_MODEL = "qwen3:8b"     # used from milestone 2
JUDGE_MODEL = "qwen3:14b"  # used from milestone 4

EMBED_BATCH_SIZE = 32      # texts per Ollama embed call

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
