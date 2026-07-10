# Manifests

Manifest files are JSON Lines indexes of public source documents. They can be committed
when they contain only metadata and public URLs.

Generated manifests that include local paths into `data/raw/` are still safe to commit if
the paths are relative and no source document text is embedded.

Example SEC record:

```json
{"company":"Apple Inc.","ticker":"AAPL","form":"10-K","source_url":"https://www.sec.gov/...","local_path":"data/raw/sec/aapl/10-k/.../aapl-20240928.htm"}
```
