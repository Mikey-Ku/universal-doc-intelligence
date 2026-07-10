# Source Collection Plan

The project should prioritize official/public documents that are stable, citable, and
legally reasonable to collect.

## Priority 1: Competitor Analysis Corpus

Start with AI/cloud infrastructure competitors:

- Microsoft (`MSFT`)
- Alphabet / Google (`GOOGL`)
- Amazon (`AMZN`)
- NVIDIA (`NVDA`)
- Apple (`AAPL`)

Useful document types:

- SEC 10-K and 10-Q filings for financials, strategy, and risk disclosures
- SEC 8-K filings for market-moving announcements
- official company newsroom posts and press releases
- official product documentation and release notes

## Why SEC Comes First

SEC EDGAR is a strong first source because it has official APIs, stable identifiers,
filing dates, public source URLs, and structured metadata. It is also technically
interesting: filings contain long prose, tables, risk sections, financial statements,
and repeated boilerplate that can stress retrieval quality.

## First Scraper Command

```bash
SEC_USER_AGENT="Michael Ku your-email@example.com" \
uv run python -m docintel.sources.sec AAPL MSFT GOOGL AMZN NVDA \
  --forms 10-K 10-Q 8-K \
  --limit 3 \
  --manifest data/manifests/sec_ai_competitors.jsonl
```

Add `--download` to save primary filing documents into ignored `data/raw/sec/`:

```bash
SEC_USER_AGENT="Michael Ku your-email@example.com" \
uv run python -m docintel.sources.sec AAPL MSFT GOOGL AMZN NVDA \
  --forms 10-K 10-Q 8-K \
  --limit 3 \
  --download \
  --manifest data/manifests/sec_ai_competitors.jsonl
```

## Evaluation Questions This Enables

- Which competitor discloses the most AI regulation risk?
- Which companies describe cloud or AI infrastructure as a strategic priority?
- Which recent 8-K filings mention product launches, partnerships, or material events?
- Do retrieved chunks cite the correct filing and date?
- Can the system distinguish product claims from risk disclosures?
