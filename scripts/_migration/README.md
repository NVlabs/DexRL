# One-time artifact conversions

Offline tools that convert artifacts written by an older dex-rl. Nothing in
training or playback imports from here.

- `convert_sapg_checkpoint.py` converts a pre-merge SAPG checkpoint and its
  resolved config to the integer-input layout (`sapg_legacy.py` holds the
  policy-config half):

  ```bash
  python -m scripts._migration.convert_sapg_checkpoint SOURCE CONFIG OUTPUT_DIR
  ```

  What it keeps and drops is in
  [the SAPG design notes](../../docs/sapg_design.md#observation-and-checkpoint-boundaries).
