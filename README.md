# GenTUS: Table Union Search via Constrained Generation of Semantic Table Identifiers

[![arXiv](https://img.shields.io/badge/arXiv-2607.00833-b31b1b.svg)](https://arxiv.org/abs/2607.00833)
[![Paper PDF](https://img.shields.io/badge/Paper-PDF-blue.svg)](https://arxiv.org/pdf/2607.00833)

Implementation of **GenTUS: Table Union Search via Constrained Generation of Semantic Table Identifiers**.

Shulun Zhang, Linting Wang, Yuwei Xu, Yingli Zhou, Jieming Shi, and Chenhao Ma

The links above point to the earlier preprint, *Generative Retrieval for Table Union Search*.

> GenTUS reformulates table union search as constrained generation over
> discrete semantic table identifiers, directly generating unionable tables
> instead of searching and reranking an explicit candidate pool.

## Why GenTUS?

Modern table union search systems typically rely on an
encode-search-refine pipeline, whose effectiveness depends on candidate-pool
recall and whose latency and storage costs grow with the data lake. GenTUS
replaces this pipeline with generative retrieval:

1. **Unionability-aware Semantic IDs** encode candidate tables as compact,
   discrete identifiers.
2. **Direct generation** predicts the identifiers of unionable tables from a
   query table.
3. **Constrained decoding** guarantees that every generated identifier maps
   to a valid table in the data lake.

## Installation

Use Python 3.11 or later.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Data

Put datasets under `datasets/` using the registered benchmark layout in
`src/data/loader.py`. For `TUS_small`, the expected layout is:

```text
datasets/TUS_small/tus/
  datalake/
    *.csv
  query/
    *.csv
  benchmark.pkl
```

`benchmark.pkl` maps query table names to unionable datalake table names:

```python
{
  "query.csv": ["candidate_a.csv", "candidate_b.csv"]
}
```

Set `GENTUS_DATA_ROOT=/path/to/datasets` if the datasets are stored outside the
repository.

## Run

Use a dataset name registered in `src/data/loader.py` and a trained table
encoder checkpoint for that dataset. The checkpoint must include the full
encoder state in `model` and its configuration in `config`.

Preview the commands or run training and evaluation together:

```bash
python scripts/run_gentus.py --dataset TUS_small --dry-run
python scripts/run_gentus.py --dataset TUS_small --encoder-checkpoint /path/to/encoder.pt
```

Training creates a query split under the output directory. Evaluation reads
the saved `split.json` and `semantic_ids.json` from the same directory.
Use `--stage train` or `--stage evaluate` to run a single stage. Set
`--output-dir` to keep separate runs in different directories. By default,
metrics and rankings are written under `results/<dataset>/seed<seed>/`.

Keep datasets, checkpoints, run configurations and outputs local. The runner
uses generic defaults unless you explicitly select `--local-config` to load
a local `configs/<dataset>.json` with input checksums.

## Tests

```bash
pytest -q
```

## Structure

```text
src/train.py          # train GenTUS and build Semantic IDs
src/evaluate.py       # evaluate on the held-out query split
src/protocol.py       # query split and ground-truth preprocessing
src/semantic_id/      # RQ-VAE and Semantic-ID management
src/model/            # seq2seq model and constrained decoder
src/data/             # dataset loading and table serialization
```
