import pytest

from docintel.ingest import load_pdf


def test_load_pdf_raises_for_missing_file(tmp_path):
    missing = tmp_path / "missing.pdf"

    with pytest.raises(FileNotFoundError, match="No document"):
        load_pdf(missing)
