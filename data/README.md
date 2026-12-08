# Data layout and access

The complete Solidity source-code dataset is not included in this repository
because of its large size. Researchers who require the full dataset may contact
the corresponding author, Gan Liu, at liugan@gzmu.edu.cn. Please briefly
describe the intended research use in the request. Access will be provided
subject to applicable institutional, licensing, and data-use requirements.

To reproduce the experiments, place the eight class folders under `data/raw/`:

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

Each folder contains Solidity source files. The script
`scripts/build_seg.py` creates the SEG graph files, and
`scripts/prepare_manifest.py` creates the source-level 70/15/15 split used for
training.

The paper reports 2,185 retained source files and 5,219 SEG instances. These
counts are produced from the source files and the SEG parser; they are not
hard-coded.
