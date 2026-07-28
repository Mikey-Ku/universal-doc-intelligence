import json

from docintel.sources.sec import (
    TRIAL_SETS,
    Company,
    accession_path,
    build_archive_url,
    filings_from_submissions,
    padded_cik,
    resolve_companies,
    write_manifest,
)


def test_trial_sets_cover_control_and_smaller_company_cohorts():
    assert TRIAL_SETS["big-tech-control"] == ("AAPL", "MSFT", "GOOGL", "AMZN", "NVDA")
    assert "GTLB" in TRIAL_SETS["focused-b2b"]
    assert "RKLB" in TRIAL_SETS["emerging-regulated"]

    all_tickers = [ticker for tickers in TRIAL_SETS.values() for ticker in tickers]
    assert len(all_tickers) == len(set(all_tickers))


def test_padded_cik_normalizes_to_ten_digits():
    assert padded_cik(320193) == "0000320193"
    assert padded_cik("0000320193") == "0000320193"


def test_resolve_companies_uses_known_competitor_fallback():
    companies = resolve_companies(["AAPL", "MSFT"], user_agent="Test test@example.com")

    assert companies["AAPL"].cik == "0000320193"
    assert companies["MSFT"].name == "Microsoft Corp."


def test_accession_path_removes_dashes():
    assert accession_path("0000320193-24-000123") == "000032019324000123"


def test_build_archive_url_uses_compact_cik_and_accession_path():
    assert build_archive_url("0000320193", "0000320193-24-000123", "aapl-20240928.htm") == (
        "https://www.sec.gov/Archives/edgar/data/"
        "320193/000032019324000123/aapl-20240928.htm"
    )


def test_filings_from_submissions_filters_forms_and_limit():
    company = Company(ticker="AAPL", cik="0000320193", name="Apple Inc.")
    submissions = {
        "filings": {
            "recent": {
                "form": ["4", "10-K", "10-Q", "8-K"],
                "accessionNumber": [
                    "ignored",
                    "0000320193-24-000001",
                    "0000320193-24-000002",
                    "0000320193-24-000003",
                ],
                "primaryDocument": ["ignored.htm", "tenk.htm", "tenq.htm", "eightk.htm"],
                "filingDate": ["2024-01-01", "2024-02-01", "2024-03-01", "2024-04-01"],
            }
        }
    }

    filings = filings_from_submissions(submissions, company, {"10-K", "8-K"}, limit=2)

    assert [filing.form for filing in filings] == ["10-K", "8-K"]
    assert filings[0].source_url.endswith("/000032019324000001/tenk.htm")


def test_write_manifest_outputs_jsonl(tmp_path):
    company = Company(ticker="AAPL", cik="0000320193", name="Apple Inc.")
    submissions = {
        "filings": {
            "recent": {
                "form": ["10-K"],
                "accessionNumber": ["0000320193-24-000001"],
                "primaryDocument": ["tenk.htm"],
                "filingDate": ["2024-02-01"],
            }
        }
    }
    filing = filings_from_submissions(submissions, company, {"10-K"}, limit=1)[0]
    manifest = tmp_path / "manifest.jsonl"

    write_manifest([filing], manifest)

    rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines()]
    assert rows[0]["ticker"] == "AAPL"
    assert rows[0]["form"] == "10-K"
