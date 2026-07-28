# Manifests

Manifest files are JSON Lines indexes of public source documents. They can be committed
when they contain only metadata and public URLs.

Generated manifests that include local paths into `data/raw/` are still safe to commit if
the paths are relative and no source document text is embedded.

Example SEC record:

```json
{"company":"Apple Inc.","ticker":"AAPL","form":"10-K","source_url":"https://www.sec.gov/...","local_path":"data/raw/sec/aapl/10-k/.../aapl-20240928.htm"}
```

The checked-in manifests are separated into evaluation cohorts:

- `sec_big_tech_control.jsonl`
- `sec_focused_b2b.jsonl`
- `sec_vertical_products.jsonl`
- `sec_emerging_regulated.jsonl`

Refresh a cohort with:

```bash
uv run python -m docintel.sources.sec --trial-set focused-b2b \
  --limit 2 --manifest data/manifests/sec_focused_b2b.jsonl
```
