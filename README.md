# ditto

Extract a whole downloaded website into JSON with about one LLM call per page template.

ditto groups the pages of a site (an HTML directory or WARC files, up to ~100k pages) by
template, shows an LLM one compressed page per template, and gets back a reusable *spec*: XPath
1.0 selectors plus a closed set of transforms. It checks every selector against every page,
repairs what fails, then extracts the whole site with no LLM calls at all. The spec is plain
data you can keep, edit and run inside your own scraper.

## Results

Scored only on pages the LLM never saw, with the same pinned model for ditto and every LLM
baseline:

- **Same accuracy as per-page LLM extraction at about 1/290 of the cost.** On the SWDE test
  split (64 sites, 8 verticals, human labels, 96,659 unseen pages) ditto scores F1 0.846 at
  $0.078 per 1,000 pages. A naive per-page LLM scores 0.845 at $22.59 per 1,000 pages.
- **1.45 LLM calls per template** on average, repairs included; every other page is plain XPath.
- **Ahead of Crawl4AI's schema generator** on the same 35 SWDE sites: F1 0.847 vs 0.831, at
  $0.060 vs $0.136 per 1,000 pages.
- **Clustering holds at scale:** adjusted Rand index 1.000 on a 100,000-page synthetic site, and
  at least 0.994 across 62 stress-test points (boilerplate, hashed class names, markup style,
  near-duplicate templates, template count).
- Also evaluated on a LiveWeb-IE snapshot (9 sites, F1 0.724) and on a Common Crawl set labeled
  from the sites' own JSON-LD (8 domains, F1 0.513 vs 0.539 for the per-page baseline; the
  labels are noisy).

<!-- results:headline:start -->
![LLM cost per 1,000 pages against F1](docs/img/headline_cost_f1.png)

LLM cost per 1,000 pages (log scale; every method's tokens at the same standard-tier list prices from `config/prices.yaml`) against normalized F1. Black star: ditto on every site. Each baseline (circle) is joined by a dotted line to ditto (star, same colour) scored on exactly that baseline's sites and pages. A method without LLM cost sits at the left edge.

Sources (latest run per config): [swde_test_ditto](eval/results/swde_test_ditto/20261027T174101Z), [swde_test_naive](eval/results/swde_test_naive/20261027T165317Z), [swde_test_crawl4ai](eval/results/swde_test_crawl4ai/20261027T181758Z), [swde_test_autoscraper](eval/results/swde_test_autoscraper/20261027T171529Z), [swde_test_handwritten](eval/results/swde_test_handwritten/20261027T172907Z), [cc_silver_ditto](eval/results/cc_silver_ditto/20261027T144715Z), [cc_silver_naive](eval/results/cc_silver_naive/20261027T152228Z), [cc_silver_crawl4ai](eval/results/cc_silver_crawl4ai/20261027T153152Z). Regenerate with `uv run ditto eval run eval/configs/<name>.yaml`, then `uv run python eval/report.py`.
<!-- results:headline:end -->

Every number comes from committed runs under `eval/results/` (frozen datasets, pinned model
ids, recorded spend), and `eval/report.py` writes the charts and tables from them. Datasets,
metrics, baselines, full tables and limitations: [docs/benchmarks.md](docs/benchmarks.md).

## How it works

| Stage | Output | LLM |
| --- | --- | --- |
| 1. ingest an HTML directory (optional `urls.tsv`) or WARC files | `pages.sqlite` | no |
| 2. parse, strip scripts and styles, compute structural paths | `fingerprints/` | no |
| 3. cluster pages into templates (MinHash LSH over path signatures) | `clusters.json` | no |
| 4. analyze each template: candidate fields, lists, tables, labels | `candidates/` | no |
| 5. build one annotated, compressed *union page* per template (at most 30k tokens) | `union/` | no |
| 6. generate a spec | `specs/draft/` | 1 call per template |
| 7. verify every selector on every page; repair within a call budget | `specs/` | repairs only |
| 8. extract | `out/<site>/<template>.jsonl`, `report.md` | no |

Two modes share one spec format: **prompted** (you list the fields in a `fields.yaml`) and
**unprompted** (the LLM names the fields the analysis found). Selectors are relative, anchored
XPath 1.0 with two or three candidates per field; table columns are addressed by header text;
nothing the model writes is ever executed. Details: [docs/how-it-works.md](docs/how-it-works.md).

## Quickstart

Python 3.11+. ditto is not on PyPI; install it from GitHub:

```bash
git clone https://github.com/luaygz/ditto && cd ditto
pip install .                         # or: pip install git+https://github.com/luaygz/ditto
echo "OPENAI_API_KEY=sk-..." > .env   # OPENAI_BASE_URL for other OpenAI-compatible endpoints

# a 200-page synthetic sample site ships with the repository
ditto run tests/fixtures/site/site --out /tmp/readme-run \
  --schema tests/fixtures/site/fields.yaml --yes
```

One JSONL file per template lands in `/tmp/readme-run/out/<site>/`, next to the specs
(`specs/`) and a run report. Without `--yes`, `ditto run` stops at two checkpoints: the
field mapping before generation and sample records before extraction.

A finished spec runs anywhere, with no LLM:

```python
from ditto import Spec

row = Spec.load("/tmp/readme-run/specs/t_b071.json").apply(html)
# {"title": ..., "published": ..., "tags": [...], "_meta": {...}}
```

## Stack

Python, lxml (XPath 1.0), datasketch (MinHash LSH), Pydantic (spec models and JSON Schema),
Typer, OpenAI-compatible and Anthropic APIs, warcio, tiktoken. Tooling: uv, ruff, mypy
`--strict`, pytest with coverage of at least 80%, GitHub Actions on Linux and macOS.

## Docs

- [How it works](docs/how-it-works.md): every stage in detail
- [Spec format](docs/spec-format.md) and [JSON Schema](docs/spec.schema.json)
- [CLI](docs/cli.md) and [Python API](docs/python-api.md)
- [Benchmarks](docs/benchmarks.md): datasets, metrics, baselines, results, limitations
- [Design decisions](docs/decisions.md)
- [Contributing](CONTRIBUTING.md) and [changelog](CHANGELOG.md)

## License

MIT, see [LICENSE](LICENSE).
