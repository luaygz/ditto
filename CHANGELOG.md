# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html). The distribution name is
`ditto-extract`; the import name and the CLI are `ditto`.

## Unreleased

## 1.0.0 - 2026-10-27

First release: the full pipeline, both modes, the evaluation harness and the published
benchmarks (SWDE test split with four baselines, SWDE development slice, Common Crawl silver
set, LiveWeb-IE snapshot, synthetic clustering curves).

### Added

- Ingest of HTML directories (optional `urls.tsv`), WARC files and URL manifests into
  `pages.sqlite`, with encoding detection and duplicate removal.
- Fingerprinting and template clustering: exact signature groups, chrome filter, MinHash LSH,
  exact Jaccard confirmation, URL-pattern tie-break.
- Cluster analysis: path statistics, candidate classification, label hints, key-value and
  record-table detection.
- Union pages: one synthetic page per template that shows every field candidate, with aligned
  splicing, comment annotations, collapse by variant and a 30k-token cap.
- Spec format: Pydantic models with a generated JSON Schema (`docs/spec.schema.json`,
  `docs/spec-format.md`), an XPath 1.0 lint, a closed transform grammar and a header-addressed
  column runner; `Spec.load(path).apply(html)`.
- LLM layer: model auto-selection, OpenAI-compatible and Anthropic adapters, response cache,
  retries, usage ledger and budget guard; structured JSON with one validated retry; Flex-tier
  calls billed at the tier multiplier.
- Spec generation in prompted and unprompted mode with versioned prompts (`prompts/`), schema
  proposal, and direct extraction for long-tail templates.
- Verification and repair: candidate scoring, winner selection, repair calls, path-induced
  fallback, cluster merge and split; extraction to JSONL with a run report.
- Checkpoints: probe (offline matcher, optional small-model call), confirm, and review with
  golden samples.
- CLI (Typer) and the Python `Site` API.
- Synthetic site generator with ground truth and a committed 200-page fixture site; an offline
  integration test runs it through `ditto run --yes` with recorded LLM responses.
- Evaluation harness (`ditto eval run`) with pinned models, frozen datasets and per-run
  `meta.json`; baselines (naive per-page LLM, Crawl4AI `generate_schema`, AutoScraper,
  hand-written XPath wrappers); `eval/report.py` writes every results table and chart in the
  README and `docs/benchmarks.md`, and `--check` fails when they are out of date.
- Datasets: SWDE download and dev/test split; Common Crawl silver set (8 domains, 4 verticals)
  with a polite downloader, JSON-LD labels and a label-noise check; LiveWeb-IE snapshot.
- Extraction speed bench `eval/bench/speed.py` (no LLM).
