"""Where results live and which version they are, so that runs are never mislabelled.

Three different things are kept apart:

* FRESH RESULTS  - written by ``experiments/run_experiments.py`` into a results folder
  (default ``experiments/results_v2/``). The folder gets a ``run_metadata.json`` that names the
  results version, when and with which code they were produced.
* SAVED-RESULT CONSISTENCY - ``experiments/verify_saved_results.py`` checks one results folder
  against itself (pairing digests, stored trajectories, re-simulation of the runs).
* HISTORICAL BASELINE REGRESSION - ``experiments/compare_with_baseline.py`` compares a results
  folder with the frozen v1 baseline in ``experiments/baselines/v1/``, whose files are checked
  against the SHA-256 values in its ``MANIFEST.json`` before use. The baseline is never written.

``experiments/results/`` is the original v1 working folder (byte-identical to the
``backup-v1-results-2026-12-19`` branch). It is kept as it was and no script writes to it any more.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS_VERSION = "v2"                                     # version written by run_experiments.py now
DEFAULT_RESULTS_DIR = ROOT / "experiments" / "results_v2"
ORIGINAL_V1_DIR = ROOT / "experiments" / "results"         # historical, read-only by convention
BASELINE_V1_DIR = ROOT / "experiments" / "baselines" / "v1"
METADATA_FILE = "run_metadata.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_commit() -> str:
    try:
        r = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, timeout=10)
        return r.stdout.strip() if r.returncode == 0 else "unknown (not a git checkout)"
    except (OSError, subprocess.SubprocessError):
        return "unknown (git not available)"


def write_run_metadata(out: Path, *, quick: bool, n_seeds: int, obstacle_counts) -> dict:
    meta = {
        "results_version": RESULTS_VERSION if not quick else f"{RESULTS_VERSION}-quick-test",
        "kind": "fresh experiment execution",
        "created_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()),
        "code_commit": _git_commit(),
        "obstacle_counts": list(obstacle_counts),
        "seeds_per_count": n_seeds,
        "final": not quick,
    }
    (out / METADATA_FILE).write_text(json.dumps(meta, indent=2))
    return meta


def results_version(folder: Path) -> str:
    """Version label of a results folder, read from its metadata; never guessed silently."""
    folder = Path(folder)
    meta = folder / METADATA_FILE
    if meta.exists():
        return json.loads(meta.read_text())["results_version"]
    manifest = folder / "MANIFEST.json"
    if manifest.exists():
        return json.loads(manifest.read_text())["results_version"]
    if folder.resolve() == ORIGINAL_V1_DIR.resolve():
        return "v1"
    raise FileNotFoundError(f"{folder} has no {METADATA_FILE} or MANIFEST.json: its version is unknown")


def check_baseline(folder: Path = BASELINE_V1_DIR) -> dict:
    """Verify every baseline file against MANIFEST.json; raise if anything changed."""
    manifest = json.loads((Path(folder) / "MANIFEST.json").read_text())
    for name, digest in manifest["files"].items():
        actual = sha256_file(Path(folder) / name)
        if actual != digest:
            raise AssertionError(f"baseline file {name} changed: {actual} != {digest}")
    return manifest
