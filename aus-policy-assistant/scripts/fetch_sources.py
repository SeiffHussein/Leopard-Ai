"""Download every document listed in data/sources.csv into data/raw/.

Run it yourself from the project root:
    python scripts/fetch_sources.py

Each row's `doc_id` becomes the file name, with an extension from `type`
(pdf or html), e.g. `catalog-2025-26.pdf`. Existing files are skipped, so it
is safe to re-run. Only public pages: nothing behind AUS sign-in.
"""

import csv
import sys
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402

HEADERS = {"User-Agent": "aus-policy-assistant (student research project)"}


def main() -> None:
    config.RAW_DIR.mkdir(parents=True, exist_ok=True)
    with open(config.SOURCES_CSV, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    for row in rows:
        ext = row["type"].strip().lower()
        if ext not in ("pdf", "html"):
            print(f"skip {row['doc_id']}: unknown type {ext!r}")
            continue
        out = config.RAW_DIR / f"{row['doc_id']}.{ext}"
        if out.exists():
            print(f"have {out.name}")
            continue
        try:
            resp = requests.get(row["url"], headers=HEADERS, timeout=30)
            resp.raise_for_status()
        except requests.RequestException as e:
            print(f"FAIL {row['doc_id']}: {e}")
            continue
        # A redirect to a sign-in page, or a wrong `type`, would save HTML as .pdf.
        content_type = resp.headers.get("Content-Type", "").lower()
        if ext not in content_type:
            print(f"FAIL {row['doc_id']}: expected {ext}, server sent {content_type!r}")
            continue
        out.write_bytes(resp.content)
        print(f"got  {out.name} ({len(resp.content) // 1024} KB)")

    print("Remember to set date_accessed in sources.csv for new files.")


if __name__ == "__main__":
    main()
