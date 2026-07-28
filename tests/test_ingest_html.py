from pathlib import Path

from docintel.ingest import load_document, load_html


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
