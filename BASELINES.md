# Baseline scope

The manuscript compares the complete model with:

- component ablations (`no_gat`, `no_codebert`);
- fusion strategies (`gated`, `max`, `unidirectional cross-attention`);
- text encoders (`CodeBERT`, `BERT`, `DistilBERT`, `ALBERT`);
- unimodal baselines (`CodeBERT-only`, `TransformerConv-only`);
- `ContractWard-style`;
- `SmartCheck` on matched source files.

The repository includes the code needed to train and evaluate the SDCA model,
component ablations, fusion alternatives, text-encoder alternatives and
unimodal baselines. The full external implementations of ContractWard and
SmartCheck are not part of the core research code. Their final comparison
values are retained in `results/paper_metrics.json`.
