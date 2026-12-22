# Frozen result baselines

`v1/` holds byte-identical copies of the first full experiment's result files (run on 2026-12-19,
branch `backup-v1-results-2026-12-19`). `MANIFEST.json` lists the SHA-256 of every file;
`experiments/compare_with_baseline.py` checks these digests before it compares anything.

No script writes to this folder. Do not edit these files: they are the historical record that
later runs are compared with.
