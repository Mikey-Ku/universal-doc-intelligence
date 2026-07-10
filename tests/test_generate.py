from docintel.generate import _format_context


def test_format_context_includes_page_citations():
    chunks = [
        {"text": "First passage.", "metadata": {"page_number": 2}},
        {"text": "Second passage.", "metadata": {"page_number": 5}},
    ]

    assert _format_context(chunks) == "[p.2]\nFirst passage.\n\n---\n\n[p.5]\nSecond passage."
