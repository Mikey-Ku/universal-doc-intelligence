"""Collect public SEC EDGAR filings for competitor-analysis corpora.

This module uses official SEC JSON endpoints:
  - company ticker map: https://www.sec.gov/files/company_tickers.json
  - submissions API: https://data.sec.gov/submissions/CIK##########.json

The collector writes a JSONL manifest and can optionally download primary filing
documents into data/raw/sec/, which is ignored by git.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from docintel.config import REPO_ROOT, settings

SEC_TICKER_URL = "https://www.sec.gov/files/company_tickers.json"
SEC_SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik}.json"
SEC_ARCHIVE_URL = "https://www.sec.gov/Archives/edgar/data/{cik}/{accession}/{document}"
DEFAULT_FORMS = ("10-K", "10-Q", "8-K")

# Each cohort stresses a different retrieval problem. Keeping these sets in code
# makes evaluation runs reproducible while the filing manifests can be refreshed.
TRIAL_SETS: dict[str, tuple[str, ...]] = {
    "big-tech-control": ("AAPL", "MSFT", "GOOGL", "AMZN", "NVDA"),
    "focused-b2b": ("GTLB", "S", "PCOR", "IOT"),
    "vertical-products": ("AXON", "TOST", "VEEV", "DUOL"),
    "emerging-regulated": ("RKLB", "JOBY", "HIMS", "LMND"),
}


@dataclass(frozen=True)
class Company:
    ticker: str
    cik: str
    name: str


KNOWN_COMPETITORS = {
    "AAPL": Company(ticker="AAPL", cik="0000320193", name="Apple Inc."),
    "MSFT": Company(ticker="MSFT", cik="0000789019", name="Microsoft Corp."),
    "GOOGL": Company(ticker="GOOGL", cik="0001652044", name="Alphabet Inc."),
    "GOOG": Company(ticker="GOOG", cik="0001652044", name="Alphabet Inc."),
    "AMZN": Company(ticker="AMZN", cik="0001018724", name="Amazon.com Inc."),
    "NVDA": Company(ticker="NVDA", cik="0001045810", name="NVIDIA Corp."),
    "META": Company(ticker="META", cik="0001326801", name="Meta Platforms Inc."),
    "CRM": Company(ticker="CRM", cik="0001108524", name="Salesforce Inc."),
    "ORCL": Company(ticker="ORCL", cik="0001341439", name="Oracle Corp."),
}


@dataclass(frozen=True)
class FilingDocument:
    company: str
    ticker: str
    cik: str
    form: str
    filing_date: str
    accession_number: str
    primary_document: str
    source_url: str
    local_path: str | None = None
    source: str = "SEC EDGAR"
    doc_type: str = "sec_filing"


def padded_cik(cik: int | str) -> str:
    """Return a 10-digit CIK string required by data.sec.gov endpoints."""
    return str(cik).strip().lstrip("0").zfill(10)


def compact_cik(cik: int | str) -> str:
    """Return a CIK without leading zeros for SEC archive URLs."""
    return str(cik).strip().lstrip("0")


def accession_path(accession_number: str) -> str:
    """Return an accession number without dashes for SEC archive URLs."""
    return accession_number.replace("-", "")


def build_archive_url(cik: str, accession_number: str, primary_document: str) -> str:
    """Build the public URL for a filing's primary document."""
    return SEC_ARCHIVE_URL.format(
        cik=compact_cik(cik),
        accession=accession_path(accession_number),
        document=primary_document,
    )


def _request_json(url: str, user_agent: str) -> Any:
    request = Request(
        url,
        headers={
            "User-Agent": user_agent,
            "Accept": "application/json",
            "Accept-Encoding": "identity",
        },
    )
    try:
        with urlopen(request, timeout=30) as response:
            return json.loads(response.read().decode("utf-8"))
    except (HTTPError, URLError) as exc:
        raise RuntimeError(
            f"Failed to fetch {url}: {exc}. SEC requests require a descriptive "
            "User-Agent with contact information, for example "
            "'Your Name your-email@example.com'."
        ) from exc


def _download(url: str, destination: Path, user_agent: str) -> None:
    request = Request(url, headers={"User-Agent": user_agent})
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        with urlopen(request, timeout=60) as response:
            destination.write_bytes(response.read())
    except (HTTPError, URLError) as exc:
        raise RuntimeError(f"Failed to download {url}: {exc}") from exc


def load_ticker_map(user_agent: str) -> dict[str, Company]:
    """Fetch SEC ticker metadata keyed by uppercase ticker."""
    data = _request_json(SEC_TICKER_URL, user_agent)
    companies: dict[str, Company] = {}
    for row in data.values():
        ticker = row["ticker"].upper()
        companies[ticker] = Company(
            ticker=ticker,
            cik=padded_cik(row["cik_str"]),
            name=row["title"],
        )
    return companies


def resolve_companies(tickers: list[str], user_agent: str) -> dict[str, Company]:
    """Resolve tickers to companies, using built-in competitor CIKs as a fallback."""
    needed = {ticker.upper() for ticker in tickers}
    companies = {ticker: company for ticker, company in KNOWN_COMPETITORS.items() if ticker in needed}
    unresolved = needed - companies.keys()

    if unresolved:
        companies.update(load_ticker_map(user_agent))

    return companies


def filings_from_submissions(
    submissions: dict[str, Any],
    company: Company,
    forms: set[str],
    limit: int,
) -> list[FilingDocument]:
    """Extract recent filing metadata from an SEC submissions response."""
    recent = submissions["filings"]["recent"]
    filings: list[FilingDocument] = []

    for index, form in enumerate(recent["form"]):
        if form not in forms:
            continue

        accession_number = recent["accessionNumber"][index]
        primary_document = recent["primaryDocument"][index]
        filings.append(
            FilingDocument(
                company=company.name,
                ticker=company.ticker,
                cik=company.cik,
                form=form,
                filing_date=recent["filingDate"][index],
                accession_number=accession_number,
                primary_document=primary_document,
                source_url=build_archive_url(company.cik, accession_number, primary_document),
            )
        )
        if len(filings) >= limit:
            break

    return filings


def collect_filings(
    tickers: list[str],
    forms: set[str],
    limit: int,
    user_agent: str,
) -> list[FilingDocument]:
    """Collect recent filing metadata for tickers from the SEC submissions API."""
    companies = resolve_companies(tickers, user_agent)
    documents: list[FilingDocument] = []

    for raw_ticker in tickers:
        ticker = raw_ticker.upper()
        if ticker not in companies:
            raise ValueError(f"Ticker not found in SEC company map: {raw_ticker}")
        company = companies[ticker]
        submissions = _request_json(SEC_SUBMISSIONS_URL.format(cik=company.cik), user_agent)
        documents.extend(filings_from_submissions(submissions, company, forms, limit))

    return documents


def write_manifest(documents: list[FilingDocument], path: Path) -> None:
    """Write filing metadata as JSON Lines."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for document in documents:
            handle.write(json.dumps(asdict(document), sort_keys=True) + "\n")


def download_documents(
    documents: list[FilingDocument],
    output_dir: Path,
    user_agent: str,
) -> list[FilingDocument]:
    """Download filing primary documents and return metadata with local paths."""
    downloaded: list[FilingDocument] = []
    for document in documents:
        local_path = (
            output_dir
            / document.ticker.lower()
            / document.form.lower().replace("/", "-")
            / accession_path(document.accession_number)
            / document.primary_document
        )
        _download(document.source_url, local_path, user_agent)
        downloaded.append(
            FilingDocument(
                **{
                    **asdict(document),
                    "local_path": str(local_path.relative_to(REPO_ROOT)),
                }
            )
        )
    return downloaded


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Collect public SEC filings into a manifest.")
    parser.add_argument("tickers", nargs="*", help="Ticker symbols, e.g. AAPL MSFT GOOGL AMZN")
    parser.add_argument(
        "--trial-set",
        choices=sorted(TRIAL_SETS),
        help="Use a reproducible evaluation cohort instead of listing tickers",
    )
    parser.add_argument(
        "--list-trial-sets",
        action="store_true",
        help="Print the available evaluation cohorts and exit",
    )
    parser.add_argument("--forms", nargs="+", default=list(DEFAULT_FORMS), help="SEC forms")
    parser.add_argument("--limit", type=int, default=3, help="Max filings per ticker")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=REPO_ROOT / "data" / "manifests" / "sec_competitors.jsonl",
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="Download primary filing documents into data/raw/sec/",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "data" / "raw" / "sec",
        help="Directory for downloaded filing documents",
    )
    parser.add_argument(
        "--user-agent",
        default=settings.sec_user_agent,
        help="Required by SEC fair-access policy. Example: 'Name email@example.com'",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    if args.list_trial_sets:
        for name, tickers in TRIAL_SETS.items():
            print(f"{name}: {' '.join(tickers)}")
        return

    tickers = list(TRIAL_SETS[args.trial_set]) if args.trial_set else args.tickers
    if not tickers:
        raise SystemExit("Provide ticker symbols or choose --trial-set.")
    if args.trial_set and args.tickers:
        raise SystemExit("Use either ticker symbols or --trial-set, not both.")
    if not args.user_agent:
        raise SystemExit(
            "Provide --user-agent or SEC_USER_AGENT, e.g. "
            "'Michael Ku michael@example.com'."
        )

    documents = collect_filings(
        tickers=tickers,
        forms=set(args.forms),
        limit=args.limit,
        user_agent=args.user_agent,
    )
    if args.download:
        documents = download_documents(documents, args.output_dir, args.user_agent)
    write_manifest(documents, args.manifest)
    print(f"Wrote {len(documents)} SEC filing records to {args.manifest}")


if __name__ == "__main__":
    main()
