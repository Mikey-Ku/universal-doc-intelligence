"""The demo page data is built only from committed results files."""

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("build_demo", ROOT / "scripts" / "build_demo.py")
build_demo = importlib.util.module_from_spec(spec)
spec.loader.exec_module(build_demo)


def test_demo_data_has_every_question_and_matches_the_run():
    data = build_demo.build()
    assert len(data["rows"]) == data["overall"]["n_questions"] == 35
    assert {r["doc_id"] for r in data["rows"]} == {d["id"] for d in data["docs"]}
    assert data["check"]["verdicts"]["rag"]["correct"] == 31
    # PDFs get page links; the HTML filing has synthetic pages and gets none.
    gitlab = next(d for d in data["docs"] if d["id"] == "gitlab-10k")
    assert gitlab["pdf_url"] is None
    assert all("—" not in d["title"] for d in data["docs"])
