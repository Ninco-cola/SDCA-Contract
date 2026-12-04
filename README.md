# SDCA-Contract

Core code for the paper **Smart Contract Vulnerability Detection Method Based
on Bimodal Fusion of Graph Structure and Text Semantics**.

The implementation contains only the final experimental path used in the
paper. Legacy experiments, unrelated plotting scripts and failed runs are not
included.

## Method

1. Build a semantic-enhanced graph (SEG) from Solidity source code with five
   node types and seven directed relation types.
2. Encode node features and graph topology with three TransformerConv layers
   and attention pooling.
3. Encode each complete source file with CodeBERT and project its 768-d `[CLS]`
   feature to 128 dimensions.
4. Fuse graph and text embeddings with SDCA: bidirectional cross-attention,
   learned gating, and Hadamard feature interaction.
5. Train one eight-class classifier with class-weighted cross-entropy.
6. Average logits from five independently trained models and aggregate graph
   logits per source file for the final source-level prediction.

## Repository structure

```text
configs/                 final model configuration
src/                     model, dataset, metrics and SEG graph builder
scripts/                 graph preparation, training and evaluation entrypoints
data/                    dataset layout and generated manifests
results/paper_metrics.json final paper metrics
tests/                   lightweight model smoke test
```

## Environment

Python 3.10 is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`.

Slither and `solc-select` are required only for SEG construction.

## Data preparation

The raw dataset is not included. Follow `data/README.md`, then run:

```bash
python scripts/build_seg.py --dataset-root data/raw --graph-root data/graphs
python scripts/prepare_manifest.py \
  --dataset-root data/raw \
  --graph-root data/graphs \
  --output-dir data/artifacts
```

Generate the frozen text representation:

```bash
python scripts/extract_text_embeddings.py \
  --dataset-root data/raw \
  --split-manifest data/artifacts/split_manifest.csv \
  --model-name microsoft/codebert-base \
  --output data/embeddings/codebert_cls768.pt
```

## Train the five main models

```bash
python scripts/train.py --seed 1 --run-group main --epochs 120
python scripts/train.py --seed 2 --run-group main --epochs 120
python scripts/train.py --seed 3 --run-group main --epochs 120
python scripts/train.py --seed 4 --run-group main --epochs 120
python scripts/train.py --seed 5 --run-group main --epochs 120
```

The script selects each checkpoint by validation Macro-F1. For the main
experiment, test evaluation is performed separately after all configurations
and checkpoints are fixed:

```bash
python scripts/evaluate_ensemble.py \
  --runs-dir runs/main \
  --split test \
  --output results/reproduced/main_test.json
```

## Paper comparisons retained in the repository

Component ablations:

```bash
python scripts/train.py --seed 1 --run-group ablations/no_gat --ablation no_gat
python scripts/train.py --seed 1 --run-group ablations/no_codebert --ablation no_codebert
```

Fusion alternatives:

```bash
python scripts/train.py --seed 1 --run-group fusion/gated --fusion gated
python scripts/train.py --seed 1 --run-group fusion/max --fusion max
python scripts/train.py --seed 1 --run-group fusion/crossatt --fusion crossatt
```

Text encoder alternatives:

```bash
python scripts/extract_text_embeddings.py --model-name bert-base-uncased \
  --dataset-root data/raw \
  --split-manifest data/artifacts/split_manifest.csv \
  --output data/embeddings/bert_cls768.pt

python scripts/train.py --seed 1 --run-group textenc/bert \
  --embedding-path data/embeddings/bert_cls768.pt --encoder-name bert
```

Unimodal baselines:

```bash
python scripts/train.py --seed 1 --run-group unimodal/codebert --model codebert
python scripts/train.py --seed 1 --run-group unimodal/transformerconv --model transformerconv
```

Run each comparison for seeds 1-5 and evaluate the corresponding run group
with `scripts/evaluate_ensemble.py`.

## Final metrics

The five-model source-level ensemble obtains 92.26% accuracy and 90.21%
Macro-F1. See `results/paper_metrics.json` for the main model, ablation,
fusion, text-encoder, unimodal and external-baseline results reported in the
paper.

## Scope note

The repository is an implementation-oriented release. It does not redistribute
the source dataset, pretrained encoder weights, checkpoints or external
ContractWard/SmartCheck implementations.
