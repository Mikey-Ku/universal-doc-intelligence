from pathlib import Path

from docintel.ingest import detect_sections, load_document, load_html, section_at


def _write(tmp_path: Path, name: str, html: str) -> Path:
    p = tmp_path / name
    p.write_text(html, encoding="utf-8")
    return p


def test_load_html_splits_into_synthetic_pages(tmp_path):
    body = " ".join(["word"] * 1000)
    path = _write(tmp_path, "filing.htm", f"<html><body><p>{body}</p></body></html>")
    pages = load_html(path, words_per_page=450)
    # 1000 words / 450 -> 3 synthetic pages, numbered from 1
    assert [p.page_number for p in pages] == [1, 2, 3]
    assert pages[0].doc_id == "filing"


def test_load_html_strips_scripts_and_styles(tmp_path):
    html = "<html><head><style>.a{color:red}</style></head><body>Hello" \
           "<script>steal()</script> world</body></html>"
    path = _write(tmp_path, "x.html", html)
    text = " ".join(p.text for p in load_html(path))
    assert "Hello" in text and "world" in text
    assert "steal()" not in text and "color:red" not in text


def test_load_document_dispatches_by_extension(tmp_path):
    path = _write(tmp_path, "doc.htm", "<html><body>alpha beta gamma</body></html>")
    pages = load_document(path)
    assert pages[0].text.startswith("alpha")


def test_detect_sections_reads_filing_item_headings():
    words = (
        "Item 1. BUSINESS Overview we sell things".split()
        + ["filler"] * 300
        + "Item 1A. RISK FACTORS Investing is risky".split()
    )
    sections = detect_sections(words)
    assert [title for _, title in sections] == [
        "Item 1. BUSINESS",
        "Item 1A. RISK FACTORS",
    ]


def test_detect_sections_skips_table_of_contents():
    # In a ToC the markers sit a few words apart; only the last should survive,
    # so ToC entries don't masquerade as real section bodies.
    toc = "Item 1. BUSINESS 3 Item 1A. RISK FACTORS 25 Item 7. MD&A 89".split()
    body = ["filler"] * 300 + "Item 1. BUSINESS Overview".split()
    sections = detect_sections(toc + body)
    assert [title for _, title in sections] == ["Item 7. MD&A", "Item 1. BUSINESS"]


def test_section_at_returns_the_nearest_preceding_anchor():
    sections = [(10, "Item 1. BUSINESS"), (100, "Item 1A. RISK FACTORS")]
    assert section_at(sections, 0) == ""            # before any heading
    assert section_at(sections, 50) == "Item 1. BUSINESS"
    assert section_at(sections, 500) == "Item 1A. RISK FACTORS"


def test_html_pages_carry_their_section(tmp_path):
    body = "Item 1. BUSINESS Overview " + " ".join(["filler"] * 600)
    path = _write(tmp_path, "filing.htm", f"<html><body>{body}</body></html>")
    pages = load_html(path, words_per_page=450)
    assert all(p.section == "Item 1. BUSINESS" for p in pages)


def test_real_html_headings_take_priority(tmp_path):
    html = "<html><body><h1>Introduction</h1>" + " ".join(["a"] * 20) + "</body></html>"
    pages = load_html(_write(tmp_path, "doc.html", html), words_per_page=450)
    assert pages[0].section == "Introduction"
