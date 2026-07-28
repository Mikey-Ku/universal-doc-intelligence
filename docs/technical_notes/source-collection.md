# Source Collection Plan

The project should prioritize official/public documents that are stable, citable, and
legally reasonable to collect.

## Evaluation Cohorts

The corpus deliberately mixes large-company controls with smaller and more specialized
companies. This prevents the product from becoming a demo that only works on familiar,
heavily discussed companies.

| Trial set | Companies | What it tests |
|---|---|---|
| `big-tech-control` | Apple, Microsoft, Alphabet, Amazon, NVIDIA | Familiar entities, very long filings, and a high-information baseline |
| `focused-b2b` | GitLab, SentinelOne, Procore, Samsara | Similar SaaS language, product overlap, and company disambiguation |
| `vertical-products` | Axon, Toast, Veeva, Duolingo | Domain vocabulary across public safety, restaurants, life sciences, and education |
| `emerging-regulated` | Rocket Lab, Joby Aviation, Hims & Hers, Lemonade | Technical claims, regulation, operational risk, and forward-looking language |

These are evaluation subjects, not sales leads. Any claim that a company needs the
product would require separate customer research.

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

## Collector Commands

List the maintained trial sets:

```bash
uv run python -m docintel.sources.sec --list-trial-sets
```

Collect one cohort:

```bash
SEC_USER_AGENT="Michael Ku your-email@example.com" \
uv run python -m docintel.sources.sec --trial-set focused-b2b \
  --forms 10-K 10-Q 8-K \
  --limit 2 \
  --manifest data/manifests/sec_focused_b2b.jsonl
```

Add `--download` to save primary filing documents into ignored `data/raw/sec/`:

```bash
SEC_USER_AGENT="Michael Ku your-email@example.com" \
uv run python -m docintel.sources.sec --trial-set focused-b2b \
  --forms 10-K 10-Q 8-K \
  --limit 2 \
  --download \
  --manifest data/manifests/sec_focused_b2b.jsonl
```

## Evaluation Questions This Enables

- Which competitor discloses the most AI regulation risk?
- Which companies describe cloud or AI infrastructure as a strategic priority?
- Which recent 8-K filings mention product launches, partnerships, or material events?
- Do retrieved chunks cite the correct filing and date?
- Can the system distinguish product claims from risk disclosures?
- Does retrieval quality change between large-company and smaller-company cohorts?
- Can the system keep similarly worded B2B software companies separate?
- Does domain-specific language reduce retrieval accuracy?
