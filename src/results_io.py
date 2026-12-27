"""Where results live and which version they are, so that runs are never mislabelled.

``experiments/run_experiments.py`` writes into a results folder (default ``experiments/results/``).
The folder gets a ``run_metadata.json`` that names the results version, when and with which code
the results were produced. ``experiments/verify_saved_results.py`` checks a folder against itself.
"""
from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS_VERSION = "v2"  # version written by run_experiments.py now
DEFAULT_RESULTS_DIR = ROOT / "experiments" / "results"
METADATA_FILE = "run_metadata.json"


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
    raise FileNotFoundError(f"{folder} has no {METADATA_FILE}: its version is unknown")
