"""How many lines of the real indexed documents would the document check remove?

    python scripts/check_document_filter.py

The document check (src/guardrails.py: clean_passage_text) replaces lines that
read like instructions to an AI. It should remove nothing from genuine AUS
documents; run this after changing its rules or re-ingesting. Prints every
removed line with its chunk id (0 lines expected).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.guardrails import REMOVED_LINE, clean_passage_text  # noqa: E402
from src.retrieve import get_collection  # noqa: E402

data = get_collection().get(include=["documents"])
removed = 0
for chunk_id, text in zip(data["ids"], data["documents"]):
    for original, cleaned in zip(text.splitlines(), clean_passage_text(text).splitlines()):
        if cleaned == REMOVED_LINE and original != REMOVED_LINE:
            removed += 1
            print(f"{chunk_id}: {original.strip()[:150]}")
print(f"{len(data['ids'])} chunks, {removed} lines would be removed")
