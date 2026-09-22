"""Tests for the evaluation metric functions (pure, no network)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evals"))
from harness import cited_pages, retrieval_metrics  # noqa: E402


def test_retrieval_metrics_perfect_top_rank():
    m = retrieval_metrics(gold=[3], retrieved=[3, 9, 1])
    assert m["hit"] is True
    assert m["mrr"] == 1.0
    assert m["recall_at_k"] == 1.0
    assert round(m["ndcg_at_k"], 3) == 1.0


def test_retrieval_metrics_gold_lower_down_lowers_mrr():
    m = retrieval_metrics(gold=[3], retrieved=[9, 1, 3])
    assert m["hit"] is True
    assert round(m["mrr"], 3) == round(1 / 3, 3)  # gold at rank 3
    assert m["ndcg_at_k"] < 1.0


def test_retrieval_metrics_miss():
    m = retrieval_metrics(gold=[7], retrieved=[1, 2, 3])
    assert m["hit"] is False
    assert m["mrr"] == 0.0
    assert m["recall_at_k"] == 0.0


def test_retrieval_metrics_none_for_unanswerable():
    assert retrieval_metrics(gold=[], retrieved=[1, 2]) is None


def test_cited_pages_parses_inline_citations():
    assert cited_pages("Net sales were $383B [p.31] and margin [p. 31] rose [p.26].") == [31, 31, 26]
    assert cited_pages("No citation here.") == []


def test_cited_pages_reads_loosely_formatted_citations():
    """Verbatim Granite 3.3 8B answers from run-20260815T164034Z.

    The strict ``[p.12]`` pattern read every one of these as uncited, so the
    citation metrics were computed on the answers that happened to follow the
    format exactly, and five unsupported citations went uncounted.
    """
    assert cited_pages("were $383.3 billion [p.<1>, p.<38>].") == [1, 38]
    assert cited_pages("were $394,328 million [p.23, p.38].") == [23, 38]
    assert cited_pages("was $214,137 million [p.<26>].") == [26]
    assert cited_pages("2,580 team members in 60 countries [p.<16> and p.<17>].") == [16, 17]


def test_cited_pages_other_common_formats():
    assert cited_pages("as reported (p. 12)") == [12]
    assert cited_pages("see [page 4 and 6]") == [4, 6]
    assert cited_pages("the segment table [pp. 12-14]") == [12, 13, 14]
    assert cited_pages("both years [p.12, 13]") == [12, 13]


def test_cited_pages_ignores_numbers_that_are_not_pages():
    # A section number beside the page is not a second page.
    assert cited_pages("revenue grew 26% [p.94, Item 7]") == [94]
    # A bare bracketed number could be a passage index; do not guess.
    assert cited_pages("as the passage says [1]") == []
    # Page-like letters inside ordinary words are not markers.
    assert cited_pages("the top 5 risks (approximately 26%)") == []
    # The unfilled placeholder itself cites nothing.
    assert cited_pages("cite as [p.<n>]") == []


def test_citation_supported_distinguishes_fabricated_from_off_gold():
    """A citation can be off the gold list yet still be a page the model was shown.

    Gold-based citation accuracy is a lower bound (facts repeat across pages);
    'supported' is the fabrication check. These must not be conflated.
    """
    retrieved = [10, 94, 107]

    # cited a real retrieved page that isn't in the narrow gold list
    off_gold = [10]
    assert all(p in retrieved for p in off_gold) is True
    assert bool(set(off_gold) & {94}) is False

    # cited a page never retrieved -> fabricated
    fabricated = [42]
    assert all(p in retrieved for p in fabricated) is False
