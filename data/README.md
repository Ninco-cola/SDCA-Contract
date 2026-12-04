# Data layout

The source dataset is intentionally not included in this repository.

Place the eight class folders under `data/raw/`:

```text
data/raw/
  0_RE_ENTRANCE/
  1_INTEGER_OVERFLOW_UNDERFLOW/
  2_TIMESTAMP_DEPENDENCY/
  3_Unhandled_Exceptions/
  4_Unchecked_Send/
  5_TX_ORIGIN/
  6_TOD/
  7_No_Vulnerability/
```

Each folder contains Solidity source files. `scripts/build_seg.py` creates the
SEG graph files, and `scripts/prepare_manifest.py` creates the source-level
70/15/15 split used for training.

The paper reports 2,185 retained source files and 5,219 SEG instances. The
exact counts are produced by the source files and the SEG parser, so they are
not hard-coded.
