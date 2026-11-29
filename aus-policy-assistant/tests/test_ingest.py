import csv

import pytest
from pypdf import PdfReader

import config
from src import ingest
from src.ingest import (
    Section,
    build_index,
    chunk_document,
    collect_chunks,
    get_client,
    group_into_sections,
    load_html,
    load_pdf,
    PdfLine,
    looks_like_heading,
    page_chapters,
    pdf_lines_to_sections,
    join_wrapped_lines,
    read_pdf_page,
    _first_chars,
    running_lines,
    read_sources,
    split_words,
)
from tests.conftest import write_simple_pdf


# ---------------------------------------------------------------- loading: HTML

def test_html_keeps_heading_path(sample_html):
    sections = {" > ".join(s.path): " ".join(s.lines) for s in load_html(sample_html)}
    assert "Academic Policies > Probation > Dismissal" in sections
    assert "two consecutive regular semesters" in sections["Academic Policies > Probation > Dismissal"]
    assert "Summer sessions" in sections["Academic Policies > Probation > Dismissal"]


def test_html_sibling_heading_closes_deeper_heading(sample_html):
    paths = [" > ".join(s.path) for s in load_html(sample_html)]
    # "Withdrawal" is an h2 after an h3: it must not stay under "Probation".
    assert "Academic Policies > Withdrawal" in paths


def test_html_keeps_text_outside_p_tags(sample_html):
    text = " ".join(" ".join(s.lines) for s in load_html(sample_html))
    assert "end of week ten" in text  # this sentence is in a bare <div>


def test_html_heading_wrapped_across_source_lines(tmp_path):
    page = tmp_path / "wrapped.html"
    page.write_text(
        "<article><header><h1>Student\n   Handbook</h1></header>"
        "<h2><a href='#'>Housing\n Rules</a></h2><p>Quiet hours start at 11 pm.</p></article>"
    )
    assert [s.path for s in load_html(page)] == [["Student Handbook", "Housing Rules"]]


def test_html_drops_scripts_menus_and_footers(sample_html):
    text = " ".join(" ".join(s.lines) for s in load_html(sample_html))
    for junk in ["tracking", "Menu item", "Copyright footer", "Unrelated news"]:
        assert junk not in text


# ---------------------------------------------------------------- loading: PDF

@pytest.mark.parametrize("line, expected", [
    ("Academic Probation", True),
    ("How to pay by Installment:", True),
    ("Students who fall below a 2.00 GPA are placed on probation.", False),  # sentence
    ("a lowercase line that continues a paragraph", False),
    ("Academic Probation ........ 37", False),  # table of contents
    ("GPA", False),                            # fewer than 4 letters
    ("Under the leadership of the", False),    # sentence fragment, ends mid-phrase
    ("College of Engineering 50", False),      # table-of-contents entry
    ("one two three four five six seven eight nine ten eleven twelve thirteen", False),
])
def test_looks_like_heading(line, expected):
    assert looks_like_heading(line) == expected


WORDS = "alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima".split()


def body(n, tag):
    """n body lines whose text is unique to `tag` (repeated lines would look
    like running headers)."""
    return [f"Body text {tag} {WORDS[i]} describing the policy in normal size." for i in range(n)]


def test_pdf_headings_from_font_size_and_bold(tmp_path):
    pdf = tmp_path / "policy.pdf"
    write_simple_pdf(pdf, [
        [("Sample Policies 2026-2027 1", 7), ("Big Cover Title", 24),
         ("Academic Standing", 14), *body(3, "standing"),
         ("Probation", 12), *body(3, "probation"),
         ("Dismissal", 10, True), *body(3, "dismissal")],
        [("Sample Policies 2026-2027 2", 7),
         ("Registration", 14), *body(3, "registration"),
         ("Course Load", 12), *body(3, "load")],
        [("Sample Policies 2026-2027 3", 7),
         ("Graduation", 14), *body(3, "graduation"),
         ("Application for", 12), ("Graduation Rules", 12), *body(3, "rules")],
    ])
    paths = [" > ".join(s.path) for s in load_pdf(pdf)]
    assert "Academic Standing > Probation > Dismissal" in paths   # size 14 > 12 > bold
    assert "Registration > Course Load" in paths                   # sibling chapter resets path
    assert "Graduation > Application for Graduation Rules" in paths  # wrapped heading joined
    # A size used once (the cover title) is not a heading level above everything.
    assert not any(p.startswith("Big Cover Title") for p in paths)


def test_pdf_running_header_removed_even_with_page_numbers(tmp_path):
    pdf = tmp_path / "policy.pdf"
    write_simple_pdf(pdf, [
        [("Sample Policies 2026-2027 " + str(n), 7), ("Chapter", 14), *body(5, word)] for n, word in [(1, "first"), (2, "second"), (3, "third")]
    ])
    text = " ".join(" ".join(s.lines) for s in load_pdf(pdf))
    assert "Sample Policies" not in text
    assert "Body text second charlie" in text


def test_pdf_without_text_gives_no_sections(tmp_path):
    pdf = tmp_path / "scanned.pdf"
    write_simple_pdf(pdf, [[]])
    assert load_pdf(pdf) == []


# ---------------------------------------------------------------- grouping

def test_group_text_before_first_heading():
    sections = group_into_sections([(None, "intro text", None), (1, "A", None), (None, "a text", None)])
    assert [s.path for s in sections] == [[], ["A"]]


def test_group_skips_headings_without_body():
    sections = group_into_sections([(1, "A", None), (2, "B", None), (None, "b text", None)])
    assert [s.path for s in sections] == [["A", "B"]]


# ---------------------------------------------------------------- chunking

def test_split_short_text_is_one_piece():
    assert split_words("one two three", 400, 50) == ["one two three"]
    assert split_words("   ", 400, 50) == []


def test_split_long_text_respects_size_and_overlap():
    words = [f"w{i}" for i in range(1000)]
    pieces = [p.split() for p in split_words(" ".join(words), 400, 50)]
    assert all(len(p) <= 400 for p in pieces)
    for prev, nxt in zip(pieces, pieces[1:]):
        assert prev[-50:] == nxt[:50]                  # 50 words of overlap
    assert pieces[0][0] == "w0" and pieces[-1][-1] == "w999"  # nothing lost


def test_chunks_start_with_title_and_heading_path(sample_html, source_row):
    chunks = chunk_document(source_row, load_html(sample_html))
    dismissal = [c for c in chunks if c.metadata["section"].endswith("Dismissal")][0]
    assert dismissal.text.startswith(
        "Sample Policies 2025-26\nAcademic Policies > Probation > Dismissal\n\n"
    )
    assert dismissal.id == "sample-policy#academic-policies/probation/dismissal#0"
    assert dismissal.metadata["url"] == "https://example.edu/policies"


def test_chunk_ids_are_stable_and_unique(sample_html, source_row):
    first = [c.id for c in chunk_document(source_row, load_html(sample_html))]
    second = [c.id for c in chunk_document(source_row, load_html(sample_html))]
    assert first == second
    assert len(set(first)) == len(first)


def test_repeated_heading_gets_new_numbers(source_row):
    sections = [Section(["Overview"], ["first"]), Section(["Overview"], ["second"])]
    ids = [c.id for c in chunk_document(source_row, sections)]
    assert ids == ["sample-policy#overview#0", "sample-policy#overview#1"]


def test_chunks_never_cross_sections(source_row, monkeypatch):
    monkeypatch.setattr(config, "CHUNK_MAX_WORDS", 10)
    monkeypatch.setattr(config, "CHUNK_OVERLAP_WORDS", 2)
    sections = [Section(["A"], ["alpha " * 25]), Section(["B"], ["beta " * 25])]
    for c in chunk_document(source_row, sections):
        body = c.text.split("\n\n", 1)[1]
        expected = "alpha" if c.metadata["section"] == "A" else "beta"
        assert set(body.split()) == {expected}


def test_text_before_first_heading_gets_a_section_name(source_row):
    chunks = chunk_document(source_row, [Section([], ["intro"])])
    assert chunks[0].metadata["section"] == "Start of document"
    assert chunks[0].id == "sample-policy#start-of-document#0"


def test_hyphenated_line_breaks_are_rejoined(source_row):
    chunks = chunk_document(source_row, [Section(["A"], ["placed on proba-", "tion today"])])
    assert "probation today" in chunks[0].text


def test_email_split_across_pdf_lines_is_redacted(source_row, monkeypatch):
    monkeypatch.setattr(config, "REDACT_CONTACTS", True)
    sections = [Section(["A"], ["write to jane.doe@aus.", "edu or john@", "aus.edu today"])]
    text = chunk_document(source_row, sections)[0].text
    assert "jane" not in text and "john" not in text
    assert text.count("[EMAIL REDACTED]") == 2


def test_contacts_kept_by_default(sample_html, source_row):
    text = " ".join(c.text for c in chunk_document(source_row, load_html(sample_html)))
    assert "tperson@example.edu" in text and "+971 6 555 0123" in text


def test_ingestion_redacts_staff_contacts(sample_html, source_row, monkeypatch):
    monkeypatch.setattr(config, "REDACT_CONTACTS", True)
    monkeypatch.setattr(config, "ALLOWED_EMAILS", {"registrar@example.edu"})
    text = " ".join(c.text for c in chunk_document(source_row, load_html(sample_html)))
    assert "tperson@example.edu" not in text
    assert "+971 6 555 0123" not in text
    assert "registrar@example.edu" in text  # central office address is allowed


# ---------------------------------------------------------------- sources + index

def write_sources(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=ingest.SOURCE_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def test_read_sources_rejects_missing_columns(tmp_path):
    path = tmp_path / "sources.csv"
    path.write_text("doc_id,title\nx,X\n")
    with pytest.raises(ValueError, match="missing columns"):
        read_sources(path)


def test_read_sources_rejects_empty_fields_and_duplicates(tmp_path, source_row):
    path = tmp_path / "sources.csv"
    write_sources(path, [{**source_row, "url": ""}])
    with pytest.raises(ValueError, match="empty"):
        read_sources(path)
    write_sources(path, [source_row, source_row])
    with pytest.raises(ValueError, match="duplicate"):
        read_sources(path)


def test_collect_chunks_skips_unlisted_files(tmp_path, sample_html, source_row):
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "sample-policy.html").write_bytes(sample_html.read_bytes())
    (raw / "not-listed.html").write_bytes(sample_html.read_bytes())
    chunks = collect_chunks(raw, {"sample-policy": source_row})
    assert chunks and {c.metadata["doc_id"] for c in chunks} == {"sample-policy"}


def fake_embed(texts):
    return [[float(len(t)), 1.0, 0.0] for t in texts]


def test_build_index_stores_chunks_and_metadata(tmp_path, sample_html, source_row):
    chunks = chunk_document(source_row, load_html(sample_html))
    assert build_index(chunks, tmp_path, embed_fn=fake_embed) == len(chunks)
    # Rebuilding replaces the collection instead of adding duplicates.
    assert build_index(chunks, tmp_path, embed_fn=fake_embed) == len(chunks)

    client = get_client(tmp_path)
    stored = client.get_collection(config.COLLECTION_NAME).get(
        ids=[chunks[0].id], include=["metadatas", "embeddings"]
    )
    assert stored["metadatas"][0]["url"] == "https://example.edu/policies"
    assert list(stored["embeddings"][0]) == fake_embed([chunks[0].text])[0]  # our vectors, not Chroma's


def test_failed_embedding_keeps_old_index(tmp_path, sample_html, source_row):
    chunks = chunk_document(source_row, load_html(sample_html))
    build_index(chunks, tmp_path, embed_fn=fake_embed)

    def broken_embed(texts):
        raise ConnectionError("Ollama is not running")

    with pytest.raises(ConnectionError):
        build_index(chunks, tmp_path, embed_fn=broken_embed)
    client = get_client(tmp_path)
    assert client.get_collection(config.COLLECTION_NAME).count() == len(chunks)


def test_html_without_main_uses_content_panel(tmp_path):
    # aus.edu layout: no <main>; content in div.panel-flexible with a side menu
    # pane inside it, and footer menus outside it.
    page = tmp_path / "aus-style.html"
    page.write_text(
        "<body><div class='panel-flexible'>"
        "<div class='panel-pane pane-menu-tree'><h2>Life at AUS</h2><ul><li>Menu link</li></ul></div>"
        "<h1>IT Policies</h1><h2>Acceptable Use Policy</h2><p>Do not share your password.</p>"
        "</div><div class='region-footer'><h2>ABOUT US</h2><p>Leadership Cabinet</p></div></body>"
    )
    sections = load_html(page)
    assert [s.path for s in sections] == [["IT Policies", "Acceptable Use Policy"]]


# ---------------------------------------------------------------- PDF line logic (no PDF file needed)

def L(text, size=8.5, bold=False):
    return PdfLine(text, size, bold)


def filler(tag, n=4):
    return [L(f"Body text {tag} {WORDS[i]} in the normal font.") for i in range(n)]


def test_running_header_skipped_only_at_page_edges():
    header = "Academic Policies and Regulations"
    pages = [[L(header, 9.5), *filler(w), L("Catalog 2026-2027 " + str(n), 7.5)]
             for n, w in [(1, "one"), (2, "two"), (3, "three")]]
    pages[1].insert(3, L(header, 8.5))          # same words in the middle of a page
    skip = running_lines(pages)
    assert (0, 0) in skip and (2, 0) in skip    # header at the top of each page
    assert (0, 5) in skip                       # footer with a changing page number
    assert (1, 3) not in skip                   # mid-page copy is body text: kept


def test_chapter_title_matching_running_header_is_kept():
    # The chapter opener prints the running header's words in a big font.
    title = "College of Engineering"
    pages = [[L(title, 22.5), *filler("opener"), L("Catalog 1", 7.5)]]
    pages += [[L(title, 9.5), L(f"Department {w}", 11), *filler(w), L(f"Catalog {n}", 7.5)]
              for n, w in [(2, "alpha"), (3, "bravo"), (4, "charlie")]]
    pages.append([L("Other Chapter", 22.5), *filler("x"), L("Catalog 5", 7.5)])
    pages.append([L("Third Chapter", 22.5), *filler("y"), L("Catalog 6", 7.5)])
    paths = [s.path for s in pdf_lines_to_sections(pages)]
    assert ["College of Engineering", "Department alpha"] in paths


def test_wrapped_heading_joined_and_capped():
    page = [L("Leave of Absence/Withdrawal from", 9.5), L("the University", 9.5), *filler("a"),
            L("First Heading", 9.5), L("Second Heading", 9.5), *filler("b"),
            L("One Two Three Four Five Six Seven", 9.5),
            L("Eight Nine Ten Eleven Twelve Thirteen", 9.5), *filler("c")]
    pages = [page, [L("Spare Heading", 9.5), *filler("d")], [L("Spare Heading", 9.5), *filler("e")]]
    paths = [" > ".join(s.path) for s in pdf_lines_to_sections(pages)]
    assert "Leave of Absence/Withdrawal from the University" in paths
    assert "First Heading Second Heading" in paths          # short: one wrapped heading
    assert "Eight Nine Ten Eleven Twelve Thirteen" in paths   # would exceed 12 words: kept apart


def test_table_of_contents_section_dropped():
    pages = [[L("Table of Contents", 12), L("College of Engineering 50"), L("Graduation 44")],
             [L("Graduation", 12), *filler("g")],
             [L("Fees", 12), *filler("f")]]
    paths = [s.path for s in pdf_lines_to_sections(pages)]
    assert ["Table of Contents"] not in paths and ["Graduation"] in paths


# ---------------------------------------------------------------- chapters from running headers

def catalog_pages(headers):
    """One page per running header; every page also has the document title footer."""
    names = ["Alpha", "Bravo", "Charlie", "Delta", "Echo", "Foxtrot", "Golf", "Hotel", "India",
             "Juliet", "Kilo", "Lima", "Mike", "November", "Oscar", "Papa", "Quebec"]
    return [[L(h, 9.5), *filler(f"top{n}", 3), L(f"{names[n]} Rules", 11), *filler(f"p{n}", 4),
             L(f"{n} Sample Catalog 2026-2027", 7.5)]
            for n, h in enumerate(headers)]


def test_chapters_come_from_running_headers():
    headers = ["Campus Life"] * 3 + ["College of Engineering"] * 4
    pages = catalog_pages(headers)
    chapters = page_chapters(pages, running_lines(pages))
    assert chapters == [("Campus Life",)] * 3 + [("College of Engineering",)] * 4
    # The footer "Sample Catalog 2026-2027" is on every page: the document title, not a chapter.
    paths = [s.path for s in pdf_lines_to_sections(pages)]
    assert ["College of Engineering", "Foxtrot Rules"] in paths
    assert ["Campus Life", "Alpha Rules"] in paths


def test_two_part_headers_keep_a_fixed_order():
    # Left and right pages print the parts in opposite order, sometimes with one space.
    left, right = "Course Descriptions   College of Engineering", "College of Engineering Course Descriptions"
    # "Course Descriptions" spans the most pages, so it comes first; when the
    # college changes, the shared part keeps its place.
    pages = catalog_pages(["Campus Life"] * 8 + [left, right] * 3
                          + ["School of Business   Course Descriptions"] * 3)
    chapters = page_chapters(pages, running_lines(pages))
    assert chapters[8:14] == [("Course Descriptions", "College of Engineering")] * 6
    assert chapters[14:] == [("Course Descriptions", "School of Business")] * 3


def test_body_sentence_at_page_edge_is_not_a_chapter():
    pages = [[L("courses are listed below"), *filler(w)] for w in ["a", "b", "c"]]
    assert page_chapters(pages, running_lines(pages)) == [(), (), ()]


def test_heading_repeating_its_parent_appears_once():
    sections = group_into_sections([(0, "Campus Life", None), (1, "Campus Life", None), (2, "Clubs", None), (None, "text", None)])
    assert sections[0].path == ["Campus Life", "Clubs"]


# ---------------------------------------------------------------- wrapped headings

@pytest.mark.parametrize("lines, heading", [
    (["Bachelor of Science in Film and", "New Media Design (BSFMD)"],
     "Bachelor of Science in Film and New Media Design (BSFMD)"),
    (["Bachelor of Science in Chemical", "and Biological Engineering", "(BSChBE)"],
     "Bachelor of Science in Chemical and Biological Engineering (BSChBE)"),
    (["Master of Fine Arts in Trans-", "Disciplinary Design"], "Master of Fine Arts in Trans-Disciplinary Design"),
])
def test_wrapped_heading_lines_are_joined(lines, heading):
    page = [L(t, 10.5, True) for t in lines] + filler("x")
    assert join_wrapped_lines(page, body=8.5)[0].text == heading


def test_separate_headings_in_same_font_stay_apart():
    page = [L("Admission Requirements", 10.5, True), L("Degree Requirements", 10.5, True)]
    assert [l.text for l in join_wrapped_lines(page, body=8.5)] == ["Admission Requirements", "Degree Requirements"]


def test_bold_run_in_title_wrapped_onto_regular_line():
    page = [L("MTH 113 Introduction to Arab/Islamic", 8.5, True),
            PdfLine("History of Mathematics (3-0-3). Explores the", 8.5, False, "History of Mathematics (3-0-3).")]
    out = join_wrapped_lines(page, body=8.5)
    assert out[0].text == "MTH 113 Introduction to Arab/Islamic History of Mathematics (3-0-3)"
    assert out[1].text == "Explores the" and not out[1].bold


def test_bracket_note_joins_heading_above():
    pages = [[L("Minor Electives", 10.5, True), L("(minimum of 9 credit hours)", 9.5), *filler("a")],
             [L("Spare Heading", 9.5), *filler("b")], [L("Spare Heading", 9.5), *filler("c")],
             [L("Other", 10.5, True), *filler("d")], [L("More", 10.5, True), *filler("e")]]
    paths = [" > ".join(s.path) for s in pdf_lines_to_sections(pages)]
    assert "Minor Electives (minimum of 9 credit hours)" in paths


def test_pdf_bold_prefix_read_from_real_file(tmp_path):
    pdf = tmp_path / "courses.pdf"
    write_simple_pdf(pdf, [[
        ("MTH 113 Introduction to Arab/Islamic", 10, True),
        [("History of Mathematics (3-0-3).", True), (" Explores the contributions of scholars.", False)],
    ]])
    lines = read_pdf_page(PdfReader(pdf).pages[0])
    assert lines[1].bold_prefix == "History of Mathematics (3-0-3)."
    assert not lines[1].bold


@pytest.mark.parametrize("text, n, start", [
    ("History of Mathematics (3-0-3). Explores", 28, "History of Mathematics (3-0-3)."),
    ("abc def", 0, ""),
    ("abc def", 6, "abc def"),
])
def test_first_chars_counts_non_space_characters(text, n, start):
    assert _first_chars(text, n) == start


# ---------------------------------------------------------------- code review fixes

def test_in_page_heading_and_table_row_are_not_chapters():
    # "Degree Requirements" repeats at line 2 in the header's own font, and a
    # "Total 15" table row repeats at the bottom: neither is a running header.
    pages = catalog_pages(["College of Engineering"] * 5 + ["Campus Life"] * 5)
    for page in pages:
        page.insert(2, L("Degree Requirements", 9.5))
        page.append(L("Total 15", 6.5, True))
    chapters = page_chapters(pages, running_lines(pages))
    assert chapters == [("College of Engineering",)] * 5 + [("Campus Life",)] * 5


def test_page_without_running_header_closes_the_chapter():
    pages = catalog_pages(["Organizational Charts"] * 3)
    pages.append([L("Mission Statement", 11), *filler("front matter", 6)])  # no running header
    paths = [s.path for s in pdf_lines_to_sections(pages)]
    assert ["Mission Statement"] in paths
    assert ["Organizational Charts", "Mission Statement"] not in paths


def test_bold_month_is_not_glued_onto_calendar_heading():
    page = [L("Fall Semester 2026", 8.5, True),
            PdfLine("June 11 Thursday Admissions application deadline", 8.5, False, "June")]
    out = join_wrapped_lines(page, body=8.5)
    assert [l.text for l in out] == ["Fall Semester 2026", "June 11 Thursday Admissions application deadline"]


def test_capitalised_the_starts_a_new_heading():
    page = [L("Benefits of Mediation", 10.5, True), L("The Mediation Process", 10.5, True)]
    assert [l.text for l in join_wrapped_lines(page, body=8.5)] == ["Benefits of Mediation", "The Mediation Process"]


def test_roman_numeral_toc_line_is_not_a_heading():
    assert not looks_like_heading("Directory xiv")


# ---------------------------------------------------------------- page numbers

def test_pdf_sections_and_chunks_record_their_start_page(tmp_path, source_row):
    pdf = tmp_path / "policy.pdf"
    write_simple_pdf(pdf, [
        [("Probation", 14, True), "Students below 2.00 are placed on probation."],
        [("Dismissal", 14, True), "Two semesters on probation can lead to dismissal."],
        [("Appeals", 14, True), "Students may appeal to the dean."],
    ])
    sections = load_pdf(pdf)
    assert [(s.path[-1], s.page) for s in sections] == [("Probation", 1), ("Dismissal", 2), ("Appeals", 3)]
    chunks = chunk_document(source_row, sections)
    assert [c.metadata["page"] for c in chunks] == [1, 2, 3]


def test_html_chunks_have_no_page(sample_html, source_row):
    assert all("page" not in c.metadata for c in chunk_document(source_row, load_html(sample_html)))


# ---------------------------------------------------------------- outdated editions

@pytest.mark.parametrize("texts, year", [
    (["FINANCIAL GRANTS AND SCHOLARSHIPS | ACADEMIC YEAR 2024–2025"], 2024),
    (["Catalog 2026–27", "replaces the 2025-2026 catalog"], 2026),
    (["Buses leave at 7:30 from the main gate."], None),
])
def test_latest_academic_year(texts, year):
    from src.ingest import latest_academic_year
    assert latest_academic_year([Section(["Fees"], texts)]) == year


def test_outdated_document_is_flagged_at_ingest(tmp_path, capsys, source_row):
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "sample-policy.html").write_text("<h1>Fees</h1><p>Fees for the academic year 2024-2025.</p>")
    collect_chunks(raw, {"sample-policy": source_row})
    assert "outdated edition" in capsys.readouterr().out


# ---------------------------------------------------------------- hidden emails

def test_cloudflare_hidden_emails_are_decoded(tmp_path):
    from src.ingest import decode_cfemail
    assert decode_cfemail("712430322232311004025f141504") == "UACSC@aus.edu"
    page = tmp_path / "conduct.html"
    page.write_text('<h1>Appeals</h1><p>Email the committee at <a href="/cdn-cgi/l/email-protection#x">'
                    '<span class="__cf_email__" data-cfemail="712430322232311004025f141504">[email&#160;protected]'
                    '</span></a> within five days.</p>')
    text = " ".join(load_html(page)[0].lines)
    assert "UACSC@aus.edu" in text and "protected" not in text
