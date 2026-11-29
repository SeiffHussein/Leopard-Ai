"""Shared test helpers. Tests never need Ollama or the real AUS documents."""

from pathlib import Path

import pytest

FIXTURES = Path(__file__).parent / "fixtures"


def _escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def write_simple_pdf(path: Path, pages: list[list]) -> None:
    """Write a minimal text PDF, one line per item, top to bottom.

    Each item is either a string (10 pt Helvetica) or a tuple
    (text, size) / (text, size, bold). Written by hand (no PDF library
    needed) so tests can check pypdf extraction plus our font-based
    heading detection on a real PDF file.
    """
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        None,  # page tree, filled in below once we know the page object numbers
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>",
    ]
    page_ids = []
    for lines in pages:
        ops = ["BT", "50 800 Td"]
        for item in lines:
            if isinstance(item, list):
                # One 10 pt line in several pieces: [(text, bold), ...], e.g. a
                # bold run-in title followed by regular text.
                ops.append("0 -16 Td")
                for text, bold in item:
                    ops.append(f"/{'F2' if bold else 'F1'} 10 Tf ({_escape(text)}) Tj")
                continue
            text, size, bold = (item, 10, False) if isinstance(item, str) else (*item, False)[:3]
            ops.append(f"/{'F2' if bold else 'F1'} {size} Tf 0 -{size + 6} Td ({_escape(text)}) Tj")
        ops.append("ET")
        stream = "\n".join(ops).encode("latin-1")
        objects.append(b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream")
        content_id = len(objects)
        objects.append(
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 842] "
            b"/Resources << /Font << /F1 3 0 R /F2 4 0 R >> >> /Contents %d 0 R >>" % content_id
        )
        page_ids.append(len(objects))
    kids = " ".join(f"{i} 0 R" for i in page_ids).encode()
    objects[1] = b"<< /Type /Pages /Kids [%s] /Count %d >>" % (kids, len(page_ids))

    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for i, obj in enumerate(objects, start=1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % i + obj + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    for off in offsets:
        out += b"%010d 00000 n \n" % off
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objects) + 1, xref)
    path.write_bytes(bytes(out))


@pytest.fixture
def sample_html() -> Path:
    return FIXTURES / "sample_policy.html"


@pytest.fixture
def source_row() -> dict:
    return {
        "doc_id": "sample-policy",
        "title": "Sample Policies 2025-26",
        "url": "https://example.edu/policies",
        "date_accessed": "2026-11-29",
        "type": "html",
    }
