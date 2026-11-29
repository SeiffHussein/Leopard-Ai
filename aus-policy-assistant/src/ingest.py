"""Milestone 1: turn the documents in data/raw/ into a searchable Chroma index.

Run from the project root:
    python -m src.ingest

For every document listed in data/sources.csv:
  1. load    PDF or HTML -> a list of lines, each marked as heading or body text
  2. group   lines -> sections, each with its heading path ("A > B > C")
  3. clean   fix whitespace and broken hyphenation (contact details are kept)
  4. chunk   split each section into chunks of at most 400 words (50 overlap)
  5. embed   nomic-embed-text through Ollama
  6. store   one Chroma collection, rebuilt from scratch on every run
"""

from __future__ import annotations

import csv
import re
import sys
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import chromadb
import ollama
from bs4 import BeautifulSoup
from pypdf import PdfReader

import config
from src.guardrails import redact_pii

SUPPORTED_SUFFIXES = {".pdf", ".html", ".htm"}
SOURCE_COLUMNS = ["doc_id", "title", "url", "date_accessed", "type"]
NO_HEADING = "Start of document"  # section name for text before the first heading


@dataclass
class Section:
    path: list[str]                                   # e.g. ["Academic Policies", "Probation"]
    lines: list[str] = field(default_factory=list)    # body text lines, not yet cleaned
    page: int | None = None   # PDF page (1-based) where the body starts; None for HTML


@dataclass
class Chunk:
    id: str          # doc_id#section-slug#n
    text: str        # title + heading path + body: this is what gets embedded
    metadata: dict   # doc_id, level, title, url, date_accessed, section, chunk_index


# ---------------------------------------------------------------- sources.csv

def read_sources(csv_path: Path) -> dict[str, dict]:
    """Read sources.csv into {doc_id: row}."""
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        missing = set(SOURCE_COLUMNS) - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{csv_path} is missing columns: {sorted(missing)}")
        sources: dict[str, dict] = {}
        for line_no, row in enumerate(reader, start=2):
            row = {k: (row.get(k) or "").strip() for k in SOURCE_COLUMNS}
            if not row["doc_id"]:
                continue
            empty = [k for k in SOURCE_COLUMNS if not row[k]]
            if empty:
                raise ValueError(f"{csv_path} line {line_no}: empty {empty}")
            if row["doc_id"] in sources:
                raise ValueError(f"{csv_path} line {line_no}: duplicate doc_id '{row['doc_id']}'")
            sources[row["doc_id"]] = row
        return sources


# ---------------------------------------------------------------- headings

def group_into_sections(lines: list[tuple[float | None, str | None, int | None]]) -> list[Section]:
    """Group (heading_level, text, page) lines into sections.

    A line with a level (1 = top) starts a new section. Its heading path is the
    stack of open headings: a level-2 heading closes any open level-2, 3 and 4
    headings, then goes under the current level-1 heading. Lines with level
    None are body text of the current section. A heading that repeats its
    parent's text ("Campus Life > Campus Life") appears once in the path.
    A heading with text None is a boundary: it closes every open heading.
    A section's page is the page of its first body line (page is None for
    HTML and for headings that come from running headers).
    """
    sections: list[Section] = []
    stack: list[tuple[float, str]] = []
    current = Section(path=[])
    for level, text, page in lines:
        if level is None:
            current.lines.append(text)
            if current.page is None:
                current.page = page
            continue
        if current.lines:
            sections.append(current)
        if text is None:
            stack, current = [], Section(path=[])
            continue
        stack = [(lvl, t) for lvl, t in stack if lvl < level] + [(level, text)]
        path: list[str] = []
        for _, t in stack:
            if not path or path[-1].lower() != t.lower():
                path.append(t)
        current = Section(path=path)
    if current.lines:
        sections.append(current)
    return sections


# ---------------------------------------------------------------- loaders

HTML_HEADING_TAGS = ["h1", "h2", "h3", "h4"]
HTML_DROP_TAGS = ["script", "style", "noscript", "nav", "aside", "form"]
PAGE_CHROME_TAGS = ["header", "footer"]  # dropped only when outside <main>/<article>
# Where the page content is: <main> if the page has one, else aus.edu's
# content panel. Falls back to <body>.
HTML_CONTENT_SELECTORS = ["main", "div.panel-flexible"]
# CSS classes of site widgets inside the content area that are not page
# content: aus.edu's side menu and its "Search results" pane of unrelated news.
HTML_DROP_CLASSES = ["pane-menu-tree", "pane-search-result"]
HEADING_MARK = "\x00H"  # temporary marker; can't appear in real page text


def decode_cfemail(encoded: str) -> str:
    """Decode an email hidden by Cloudflare's email protection.

    aus.edu pages show "[email protected]" and keep the address in a
    data-cfemail attribute: hex bytes where the first byte is a key and each
    following byte XOR the key is one character of the address."""
    data = bytes.fromhex(encoded)
    return "".join(chr(b ^ data[0]) for b in data[1:])


def unhide_emails(soup: BeautifulSoup) -> None:
    """Put the real address back wherever Cloudflare hid one."""
    for tag in soup.find_all(attrs={"data-cfemail": True}):
        tag.replace_with(decode_cfemail(tag["data-cfemail"]))


def load_html(path: Path) -> list[Section]:
    """Load an HTML page. Headings come from the h1-h4 tags."""
    soup = BeautifulSoup(path.read_bytes(), "html.parser")
    unhide_emails(soup)                       # public contacts are meant to be shown
    for tag in soup(HTML_DROP_TAGS):          # menus, scripts, forms: not policy text
        tag.decompose()
    for tag in soup.find_all(class_=HTML_DROP_CLASSES):  # unrelated site widgets
        tag.decompose()
    for tag in soup(PAGE_CHROME_TAGS):        # site banner and footer, but keep an
        if not tag.find_parent(["main", "article"]):  # <article><header><h1> title
            tag.decompose()
    root = next((soup.select_one(sel) for sel in HTML_CONTENT_SELECTORS if soup.select_one(sel)),
                soup.body or soup)
    # Replace each heading with a marker line, then read all text in page order.
    for h in root.find_all(HTML_HEADING_TAGS):
        title = " ".join(h.get_text(" ").split())  # headings may wrap across source lines
        h.replace_with(f"\n{HEADING_MARK}{h.name[1]} {title}\n" if title else "")
    lines = []
    for line in root.get_text("\n").splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith(HEADING_MARK):
            level, title = line[len(HEADING_MARK):].split(" ", 1)
            lines.append((int(level), title, None))
        else:
            lines.append((None, line, None))
    return group_into_sections(lines)


# ---------------------------------------------------------------- PDF headings
#
# PDFs have no heading tags, but headings are printed in a bigger or bold font.
# So for every line we record its font size and whether it is bold, then:
#   - the body size is the size most of the document's text uses
#   - sizes are rounded to 0.5 pt, so tiny differences don't create new levels
#   - lines bigger than the body are headings; the biggest size is level 1,
#     the next level 2, and so on. Only sizes used by at least 3 lines count,
#     so a one-off cover title doesn't become level 1 above everything.
#   - whole-line bold text at body size ("Suspension") is the lowest level
# A line must also look like a heading (short, not a sentence).

@dataclass
class PdfLine:
    text: str
    size: float   # font size in points (most of the line's characters)
    bold: bool    # True if every character is in a bold font
    bold_prefix: str = ""   # the bold text the line starts with ("" if it starts in regular)


BOLD_FONT_RE = re.compile(r"bold|black|heavy|semibold", re.IGNORECASE)
TOC_LINE_RE = re.compile(r"\.{3,}")                 # "Probation ........ 37"
PAGE_NUMBER_RE = re.compile(r"^(page\s*)?\d+(\s*(of|/)\s*\d+)?$", re.IGNORECASE)
MIN_HEADING_USES = 3   # a heading size must be used by at least this many lines


def _squash(text: str) -> str:
    return re.sub(r"\s+", "", text)


def read_pdf_page(page) -> list[PdfLine]:
    """Return a page's lines with their font size and boldness.

    pypdf's extract_text() gives well-spaced lines; its visitor callback gives
    each text piece with its font. We group the pieces into lines by their
    vertical position, then attach that font info to the extract_text() line
    with the same characters (ignoring spaces). Unmatched lines get size 0
    (treated as body text).
    """
    groups: list[dict] = []
    current = None

    def visit(text, cm, tm, font, font_size):
        nonlocal current
        y = round(tm[5] * cm[3] + cm[5])
        if text.strip():
            size = font_size * abs(tm[3] or tm[0]) * abs(cm[3] or 1)
            size = round(size * 2) / 2   # nearest 0.5 pt: 22.6 and 22.5 are the same style
            bold = bool(BOLD_FONT_RE.search(str((font or {}).get("/BaseFont", ""))))
            if current is None or current["y"] != y:
                current = {"y": y, "pieces": []}
                groups.append(current)
            current["pieces"].append((text, size, bold))
        if "\n" in text:
            current = None

    text = page.extract_text(visitor_text=visit) or ""
    styles: dict[str, tuple[float, bool, int]] = {}
    for g in groups:
        sizes: Counter = Counter()
        bold_chars = total = 0
        prefix = 0            # non-space characters in the leading bold pieces
        in_prefix = True
        for piece, size, bold in g["pieces"]:
            n = len(_squash(piece))
            sizes[size] += n
            total += n
            bold_chars += n if bold else 0
            in_prefix = in_prefix and bold
            prefix += n if in_prefix else 0
        key = _squash("".join(p for p, _, _ in g["pieces"]))
        styles.setdefault(key, (sizes.most_common(1)[0][0], bold_chars == total, prefix))

    lines = []
    for line in text.splitlines():
        line = line.strip()
        if line:
            size, bold, prefix = styles.get(_squash(line), (0.0, False, 0))
            lines.append(PdfLine(line, size, bold, _first_chars(line, prefix)))
    return lines


def _first_chars(text: str, n: int) -> str:
    """The start of `text` that holds its first n non-space characters."""
    seen = 0
    for i, c in enumerate(text):
        if seen == n:
            return text[:i].rstrip()
        seen += not c.isspace()
    return text if seen == n else text[:0]


def running_lines(pages: list[list[PdfLine]]) -> set[tuple[int, int]]:
    """Find running headers and footers. Returns (page index, line index)
    positions to skip.

    A running header is text in the top or bottom 3 lines of a page that
    repeats there on at least 3 pages, compared with digits ignored (so
    "Catalog 2026-2027 38" and "... 39" match). Only those edge positions are
    skipped, never the same words in the middle of a page. A copy printed
    bigger than the header's usual size is a real chapter title (the chapter
    opener repeats the running header's words in a large font) and is kept.
    """
    def key(text: str) -> str:
        return re.sub(r"\d+", "#", text)

    def edges(page):
        n = len(page)
        return [i for i in range(n) if i < 3 or i >= n - 3]

    pages_with: Counter = Counter()
    sizes: dict[str, Counter] = {}
    for page in pages:
        keys = {key(page[i].text) for i in edges(page)}
        pages_with.update(keys)
        for i in edges(page):
            sizes.setdefault(key(page[i].text), Counter())[page[i].size] += 1
    repeated = {k for k, n in pages_with.items() if n >= 3}

    skip = set()
    for p, page in enumerate(pages):
        for i in edges(page):
            k = key(page[i].text)
            if k in repeated and page[i].size <= sizes[k].most_common(1)[0][0] + 0.3:
                skip.add((p, i))
    return skip


DOC_TITLE_SHARE = 0.6  # a running header on 60%+ of pages is the document's own title
SMALL_WORDS = {"a", "an", "and", "as", "at", "by", "for", "from", "in", "of", "on", "or", "the", "to", "with", "&"}


def is_title_case(text: str) -> bool:
    """True if every word except small words ("of", "and") starts with a capital
    or a digit: "College of Architecture, Art and Design" yes, "courses are
    listed below" no."""
    words = [w for w in text.split() if w[0].isalnum()]
    big = [w for w in words if w.lower() not in SMALL_WORDS]
    return bool(big) and words[0][0].isupper() and all(w[0].isupper() or w[0].isdigit() for w in big)


def page_chapters(pages: list[list[PdfLine]], skip: set[tuple[int, int]]) -> list[tuple[str, ...]]:
    """The chapter each page belongs to, read from its running header.

    Catalogs print the chapter name ("College of Engineering") in the running
    header; the chapter's opening page is often an image with no text, so the
    header is the only place the name exists. Returns, per page, a tuple of
    header parts: () when the page has no chapter header.

    - only the page's first line counts, if it is a running line (see
      running_lines) printed in the running header's style (the most common
      size/bold of those first lines). In-page headings ("Degree
      Requirements" at line 2, same font) and table rows ("Total 15") also
      repeat at page edges and would otherwise become chapters
    - parts are split on 2+ spaces ("College of Engineering   Undergraduate
      Course Descriptions"); a part that is just two other known parts joined
      by one space is split too
    - page numbers at either end are dropped ("179 Undergraduate Catalog...")
    - only Title Case parts count: chapter names are titles, while body
      sentences that happen to repeat at a page edge are not
    - parts on DOC_TITLE_SHARE of the pages or more are the document title
      ("Undergraduate Catalog 2026-2027"), not a chapter
    - left and right pages print the parts in opposite order, so the order is
      fixed: parts shared with the previous page's chapter keep their place
      first, new parts follow, the one spanning the most pages first
    """
    first_styles = Counter((page[0].size, page[0].bold) for p, page in enumerate(pages)
                           if page and (p, 0) in skip)
    if not first_styles:
        return [() for _ in pages]
    header_style = first_styles.most_common(1)[0][0]

    raw: list[list[str]] = []
    for p, page in enumerate(pages):
        parts: list[str] = []
        if page and (p, 0) in skip and (page[0].size, page[0].bold) == header_style:
            for part in re.split(r"\s{2,}", page[0].text.strip()):
                part = re.sub(r"^\d+\s+|\s+\d+$", "", part).strip()
                if (sum(c.isalpha() for c in part) >= 4 and is_title_case(part)
                        and part not in parts):
                    parts.append(part)
        raw.append(parts)

    known = {part for parts in raw for part in parts}

    def split_joined(part: str) -> list[str]:
        for a in known:
            rest = part[len(a) + 1:]
            if part.startswith(a + " ") and rest in known:
                return [a, rest]
        return [part]

    raw = [[x for part in parts for x in split_joined(part)] for parts in raw]
    pages_with = Counter(x for parts in raw for x in set(parts))
    limit = DOC_TITLE_SHARE * len(pages)
    chapters: list[tuple[str, ...]] = []
    previous: tuple[str, ...] = ()
    for parts in raw:
        parts_set = {x for x in parts if pages_with[x] < limit}
        kept = [x for x in previous if x in parts_set]
        new = sorted(parts_set - set(kept), key=lambda x: (-pages_with[x], x))
        chapter = tuple(kept + new)
        chapters.append(chapter)
        previous = chapter or previous
    return chapters


# Words a heading never ends with; a line ending in one is a wrapped sentence
# fragment ("Under the leadership of the") or the first half of a heading.
DANGLING_WORDS = {"a", "an", "and", "as", "at", "by", "for", "from", "in", "of",
                  "on", "or", "the", "to", "with", "&"}
TRAILING_PAGE_NUMBER_RE = re.compile(r"\s(\d{1,3}|[ivxl]{1,5})$")  # TOC: "College of Engineering 50", "Directory xiv"
MAX_HEADING_WORDS = 12


def looks_like_heading(text: str) -> bool:
    """Shape check for a candidate heading: short, not a sentence, not a
    table-of-contents entry, at least 4 letters, doesn't start lowercase and
    doesn't end mid-phrase ("... of the")."""
    words = text.split()
    return (
        0 < len(words) <= MAX_HEADING_WORDS
        and not text.endswith((".", ",", ";"))
        and words[-1].lower() not in DANGLING_WORDS
        and not TOC_LINE_RE.search(text)
        and not TRAILING_PAGE_NUMBER_RE.search(text)
        and sum(c.isalpha() for c in text) >= 4
        and not text[0].islower()
    )


def _continues(prev: str, nxt: str) -> bool:
    """True if `nxt` reads as the second half of a wrapped heading `prev`:
    prev ends mid-phrase ("Film and", "Trans-") or nxt starts like a
    continuation ("and Biological Engineering", "(BSChBE)", "engineering")."""
    first = nxt.split()[0]
    return (prev.split()[-1].lower() in DANGLING_WORDS | {"-", "–"}
            or prev.endswith("-")
            or first in DANGLING_WORDS          # lowercase "and ...", not a new "The ..."
            or nxt[0] in "(["
            or nxt[0].islower())


def _join(prev: str, nxt: str) -> str:
    # "Trans-" + "Disciplinary" -> "Trans-Disciplinary"; otherwise add a space
    return prev + nxt if re.search(r"\w-$", prev) else f"{prev} {nxt}"


def join_wrapped_lines(page: list[PdfLine], body: float) -> list[PdfLine]:
    """Join headings printed across two or more lines.

    Only lines in a heading style (bold, or bigger than the body size) are
    joined; body text printed slightly bigger than the document's usual body
    size can be joined into one long line, which is harmless.

    - Same font on both lines: join when the second line continues the first
      (see _continues), e.g. "Bachelor of Science in Chemical" + "and
      Biological Engineering" + "(BSChBE)".
    - A bold run-in title ("MTH 113 Introduction to Arab/Islamic") whose bold
      text wraps onto a line that then continues in regular text ("History of
      Mathematics (3-0-3). Explores..."): the bold start moves into the
      heading (without its closing full stop), the rest stays body text. The
      bold start must end with "." as run-in titles do, so a bold month
      ("June") under a bold calendar heading is not glued onto it.
    """
    out: list[PdfLine] = []
    for line in page:
        prev = out[-1] if out else None
        styled = prev is not None and (prev.bold or prev.size > body + 0.3)
        if (styled and (prev.size, prev.bold) == (line.size, line.bold)
                and _continues(prev.text, line.text)):
            out[-1] = PdfLine(_join(prev.text, line.text), line.size, line.bold, line.bold_prefix)
        elif (styled and prev.bold and not line.bold
                and line.bold_prefix.endswith(".")   # run-in titles end "(3-0-3)."; a calendar
                and abs(prev.size - line.size) <= 0.3  # month or table cell doesn't
                and not prev.text.endswith((".", ":"))):
            title = _join(prev.text, line.bold_prefix).rstrip(".")
            out[-1] = PdfLine(title, prev.size, True, title)
            out.append(PdfLine(line.text[len(line.bold_prefix):].strip(), line.size, False))
        else:
            out.append(line)
    return [l for l in out if l.text]


def heading_levels(pages: list[list[PdfLine]]) -> tuple[float, dict[float, int]]:
    """Find the body font size and map each bigger heading size to a level
    (biggest = 1). Returns (body_size, {size: level})."""
    chars: Counter = Counter()
    for page in pages:
        for l in page:
            chars[l.size] += len(l.text)
    if not chars:
        return 0.0, {}
    body = chars.most_common(1)[0][0]
    # Count heading-shaped lines per bigger size. A size used only once or
    # twice (a cover title, a one-off banner) is not a heading level: if it
    # were level 1 it would sit on top of every path in the document.
    uses: Counter = Counter(
        l.size for page in pages for l in page
        if l.size > body + 0.3 and looks_like_heading(l.text)
    )
    bigger = sorted((size for size, n in uses.items() if n >= MIN_HEADING_USES), reverse=True)
    return body, {size: i + 1 for i, size in enumerate(bigger)}


def pdf_lines_to_sections(pages: list[list[PdfLine]]) -> list[Section]:
    """Turn styled PDF lines into sections (see the PDF headings notes above)."""
    skip = running_lines(pages)
    chapters = page_chapters(pages, skip)
    pages = [[l for i, l in enumerate(page) if (p, i) not in skip]
             for p, page in enumerate(pages)]
    body, size_level = heading_levels(pages)
    pages = [join_wrapped_lines(page, body) for page in pages]
    bold_level = len(size_level) + 1

    lines: list[tuple[float | None, str | None]] = []
    prev_was_heading = False
    chapter: tuple[str, ...] = ()
    for p, page in enumerate(pages):
        prev_was_heading = False            # never join headings across pages
        # A new running header starts a chapter. Its parts get levels 0, 0.01...
        # so they sit above every font-size level (which start at 1).
        if chapters[p] and chapters[p] != chapter:
            chapter = chapters[p]
            lines.extend((k / 100, part, None) for k, part in enumerate(chapter))
        # A page with text but no running header (front matter) is outside any
        # chapter: close it, so it isn't filed under the previous chapter.
        # Image-only chapter openers have no text and keep the chapter open.
        elif not chapters[p] and chapter and page:
            chapter = ()
            lines.append((0, None, None))
        for l in page:
            if PAGE_NUMBER_RE.match(l.text):
                continue
            level = None
            if looks_like_heading(l.text):
                if l.size in size_level:
                    level = size_level[l.size]
                elif l.bold and abs(l.size - body) <= 0.3:
                    level = bold_level
            # Two adjacent heading lines at the same level are one heading
            # printed on two lines, if together they are still heading-length.
            # A heading line in brackets right under another heading is a
            # note on it ("Minor Electives" + "(minimum of 9 credit hours)").
            joined = f"{lines[-1][1]} {l.text}" if lines else ""
            if (level is not None and prev_was_heading
                    and (lines[-1][0] == level or l.text.startswith("("))
                    and len(joined.split()) <= MAX_HEADING_WORDS):
                lines[-1] = (lines[-1][0], joined, lines[-1][2])
            else:
                lines.append((level, l.text, p + 1))     # pages are 1-based in links
            prev_was_heading = level is not None
    sections = group_into_sections(lines)
    # The table of contents only repeats headings; it would compete with the
    # real sections at retrieval time.
    return [s for s in sections if "Table of Contents" not in s.path]


def load_pdf(path: Path) -> list[Section]:
    """Load a PDF. Headings are lines in a bigger or bold font (see above)."""
    return pdf_lines_to_sections([read_pdf_page(p) for p in PdfReader(path).pages])


def load_document(path: Path) -> list[Section]:
    if path.suffix.lower() == ".pdf":
        return load_pdf(path)
    return load_html(path)


# ---------------------------------------------------------------- clean + chunk

def clean_text(text: str) -> str:
    """Normalise unicode, re-join words hyphenated across lines, collapse whitespace."""
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"([a-z])-\n([a-z])", r"\1\2", text)   # "proba-\ntion" -> "probation"
    # Re-join emails a PDF broke across lines, so they stay usable (and redactable):
    # "jane@\naus.edu" and "jane.doe@aus.\nedu" -> "jane.doe@aus.edu"
    text = re.sub(r"(\w)\s*@\s*(\w)", r"\1@\2", text)
    text = re.sub(r"(@[\w.-]+\.)\s+([a-z]{2,})\b", r"\1\2", text)
    return re.sub(r"\s+", " ", text).strip()


def split_words(text: str, max_words: int, overlap: int) -> list[str]:
    """Split text into pieces of at most max_words, each starting `overlap`
    words before the previous piece ended."""
    assert 0 <= overlap < max_words, "overlap must be smaller than max_words"
    words = text.split()
    if len(words) <= max_words:
        return [" ".join(words)] if words else []
    step = max_words - overlap
    pieces = []
    for start in range(0, len(words), step):
        pieces.append(" ".join(words[start:start + max_words]))
        if start + max_words >= len(words):
            break
    return pieces


def doc_level(doc_id: str) -> str:
    """The students a document applies to, from its doc_id prefix:
    "graduate" (gr-...), "undergraduate" (ug-...) or "all" (everything else)."""
    if doc_id.startswith(config.GRADUATE_DOC_PREFIX):
        return "graduate"
    if doc_id.startswith(config.UNDERGRAD_DOC_PREFIX):
        return "undergraduate"
    return "all"


def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-") or "untitled"


def chunk_document(source: dict, sections: list[Section]) -> list[Chunk]:
    """Turn one document's sections into chunks with stable ids and metadata.

    `source` is the document's row from sources.csv. A chunk never spans two
    sections. The id is doc_id#heading-path-slug#n, where n counts the chunks
    with that slug (so repeated headings like "Overview" still get unique ids).
    """
    def clean(text: str) -> str:
        text = clean_text(text)
        if config.REDACT_CONTACTS:
            text = redact_pii(text, config.ALLOWED_EMAILS, config.ALLOWED_PHONES)
        return text

    doc_id, title = source["doc_id"].strip(), source["title"].strip()
    chunks: list[Chunk] = []
    seen: Counter = Counter()
    for section in sections:
        body = clean("\n".join(section.lines))
        if not body:
            continue
        path = [clean(h) for h in section.path]
        section_name = " > ".join(path) or NO_HEADING
        slug = "/".join(slugify(h) for h in path) or slugify(NO_HEADING)
        for piece in split_words(body, config.CHUNK_MAX_WORDS, config.CHUNK_OVERLAP_WORDS):
            n = seen[slug]
            seen[slug] += 1
            chunks.append(Chunk(
                id=f"{doc_id}#{slug}#{n}",
                text=f"{title}\n{section_name}\n\n{piece}",
                metadata={
                    "doc_id": doc_id,
                    "level": doc_level(doc_id),   # used by retrieval's level filter
                    "title": title,
                    "url": source["url"].strip(),
                    "date_accessed": source["date_accessed"].strip(),
                    "section": section_name,
                    "chunk_index": n,  # the n in the id: counts chunks per heading path
                    # PDF page where the section starts (Chroma metadata can't be None)
                    **({"page": section.page} if section.page else {}),
                },
            ))
    return chunks


# ---------------------------------------------------------------- embed + store

def embed_texts(texts: list[str], prefix: str = "search_document: ") -> list[list[float]]:
    """Embed texts with nomic-embed-text. The model was trained with task
    prefixes: "search_document: " for passages, "search_query: " for questions."""
    vectors = []
    for i in range(0, len(texts), config.EMBED_BATCH_SIZE):
        batch = [prefix + t for t in texts[i:i + config.EMBED_BATCH_SIZE]]
        vectors.extend(ollama.embed(model=config.EMBED_MODEL, input=batch)["embeddings"])
    return vectors


def get_client(chroma_dir: Path) -> chromadb.ClientAPI:
    """Open the local Chroma store (telemetry off). Use this everywhere so the
    settings always match: Chroma refuses two clients with different settings."""
    return chromadb.PersistentClient(
        path=str(chroma_dir), settings=chromadb.Settings(anonymized_telemetry=False)
    )


def build_index(chunks: list[Chunk], chroma_dir: Path, embed_fn=embed_texts) -> int:
    """Embed all chunks, then replace the Chroma collection with them.

    Embedding happens first, so if Ollama fails the old index is left intact.
    Returns the number of chunks stored.
    """
    ids = [c.id for c in chunks]
    if len(set(ids)) != len(ids):
        dupes = [i for i, n in Counter(ids).items() if n > 1]
        raise ValueError(f"duplicate chunk ids: {dupes[:5]}")
    embeddings = embed_fn([c.text for c in chunks])

    client = get_client(chroma_dir)
    if config.COLLECTION_NAME in [c.name for c in client.list_collections()]:
        client.delete_collection(config.COLLECTION_NAME)
    # embedding_function=None: we always pass our own nomic vectors, so Chroma
    # must never fall back to its built-in model.
    collection = client.create_collection(
        config.COLLECTION_NAME, metadata={"hnsw:space": "cosine"}, embedding_function=None
    )
    batch = 500
    for i in range(0, len(chunks), batch):
        part = chunks[i:i + batch]
        collection.add(
            ids=[c.id for c in part],
            embeddings=embeddings[i:i + batch],
            documents=[c.text for c in part],
            metadatas=[c.metadata for c in part],
        )
    return collection.count()


# ---------------------------------------------------------------- main

# An academic year: "2024–2025", "2024-25", "2026 – 2027".
ACADEMIC_YEAR_RE = re.compile(r"\b(20\d\d)\s*[–-]\s*(?:20)?\d\d\b")


def latest_academic_year(sections: list[Section]) -> int | None:
    """The most recent academic year a document mentions (its start year),
    or None if it mentions none. Used to spot outdated editions."""
    years = [int(m.group(1)) for s in sections
             for text in s.path + s.lines for m in ACADEMIC_YEAR_RE.finditer(text)]
    return max(years) if years else None


def collect_chunks(raw_dir: Path, sources: dict[str, dict]) -> list[Chunk]:
    """Load and chunk every listed document in raw_dir, printing a line per file."""
    files = sorted(p for p in raw_dir.iterdir() if p.suffix.lower() in SUPPORTED_SUFFIXES)
    all_chunks: list[Chunk] = []
    used: set[str] = set()
    for path in files:
        doc_id = path.stem
        if doc_id not in sources:
            print(f"  skip {path.name}: no row with doc_id '{doc_id}' in sources.csv")
            continue
        if doc_id in used:
            print(f"  skip {path.name}: another file already has doc_id '{doc_id}'")
            continue
        used.add(doc_id)
        sections = load_document(path)
        chunks = chunk_document(sources[doc_id], sections)
        if not chunks:
            print(f"  WARN {path.name}: no text found (a scanned PDF needs OCR)")
        else:
            print(f"  {path.name}: {len(sections)} sections, {len(chunks)} chunks")
        year = latest_academic_year(sections)
        if year is not None and year < config.CURRENT_ACADEMIC_YEAR:
            print(f"  WARN {path.name}: newest academic year mentioned is {year}–{year + 1}; "
                  f"is this an outdated edition?")
        all_chunks.extend(chunks)
    for doc_id in sorted(set(sources) - used):
        print(f"  WARN '{doc_id}' is in sources.csv but has no file in {raw_dir}")
    return all_chunks


def main() -> None:
    sources = read_sources(config.SOURCES_CSV)
    print(f"Loading documents from {config.RAW_DIR}")
    chunks = collect_chunks(config.RAW_DIR, sources)
    if not chunks:
        sys.exit("No chunks to index. Add documents to data/raw/ and rows to data/sources.csv.")
    print(f"Embedding {len(chunks)} chunks with {config.EMBED_MODEL}...")
    try:
        count = build_index(chunks, config.CHROMA_DIR)
    except ConnectionError:
        sys.exit("Can't reach Ollama. Start it (open the Ollama app or run `ollama serve`).")
    except ollama.ResponseError as e:
        sys.exit(f"Ollama error: {e}. Did you run `ollama pull {config.EMBED_MODEL}`?")
    print(f"Done: {count} chunks in collection '{config.COLLECTION_NAME}' at {config.CHROMA_DIR}")


if __name__ == "__main__":
    main()
