# data/raw

Drop source documents here. They are **gitignored** (never committed).

## Example: Apple 10-K

Download Apple Inc.'s fiscal-2023 Form 10-K (annual report) and save it as:

```
data/raw/apple-10k.pdf
```

Source: SEC EDGAR — search "Apple Inc 10-K" at https://www.sec.gov/cgi-bin/browse-edgar
(or Apple Investor Relations). The fiscal-2023 10-K covers the year ended Sept 30, 2023.

Then build the index:

```bash
uv run python -m docintel.pipeline --index data/raw/apple-10k.pdf
```
