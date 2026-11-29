"""Export every document in data/sources.csv as plain text, for the eval
question writer and answer checker.

    python scripts/export_text.py

Writes eval/drafts/source_text/<doc_id>.txt: a header (title, URL), then the
document's text, PDFs with "=== page N ===" markers (N is the PDF page, the
same number the app's #page= links use). This is the raw library output
(pypdf / BeautifulSoup), not our chunking or heading detection, so the
subagents never see how the pipeline splits documents. Evidence quotes copied
from these files can then be found in the index's chunks.
"""

import re
import sys
from pathlib import Path

from bs4 import BeautifulSoup
from pypdf import PdfReader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402
from src.ingest import read_sources, unhide_emails  # noqa: E402

OUT_DIR = config.ROOT / "eval" / "drafts" / "source_text"


def pdf_text(path: Path) -> str:
    pages = []
    for n, page in enumerate(PdfReader(path).pages, start=1):
        pages.append(f"=== page {n} ===\n{(page.extract_text() or '').strip()}")
    return "\n\n".join(pages)


def html_text(path: Path) -> str:
    soup = BeautifulSoup(path.read_bytes(), "html.parser")
    unhide_emails(soup)                     # same as ingest: real addresses, not "[email protected]"
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()
    text = (soup.body or soup).get_text("\n")
    lines = [line.strip() for line in text.splitlines()]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for doc_id, row in read_sources(config.SOURCES_CSV).items():
        path = config.RAW_DIR / f"{doc_id}.{row['type']}"
        if not path.exists():
            print(f"missing {path.name}")
            continue
        body = pdf_text(path) if path.suffix == ".pdf" else html_text(path)
        header = f"# {row['title']}\n# doc_id: {doc_id}\n# url: {row['url']}\n\n"
        (OUT_DIR / f"{doc_id}.txt").write_text(header + body, encoding="utf-8")
        print(f"{doc_id}.txt  {len(body.split()):>7} words")


if __name__ == "__main__":
    main()
