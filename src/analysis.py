"""Summary statistics and paired comparisons computed from the raw run table."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import stats

METHOD_LABELS = {"improved": "Improved A* + Greedy", "plain": "Plain A* + Nearest-first"}


def wilson_ci(k: int, n: int, z: float = 1.959964) -> tuple:
    """95% Wilson score interval for a proportion k/n."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (centre - half, centre + half)


def summarise(raw: pd.DataFrame) -> pd.DataFrame:
    """One row per (obstacle count, method).

    Path length / turning angle / steps are averaged over SUCCESSFUL runs only
    (n_success observations); completion rate is over ALL runs (failures included).
    ``path_length_*`` / ``turning_angle_*`` are the WAYPOINT POLYLINE; ``executed_cell_*`` (only
    present for v2 run tables) is the cell trajectory the robot actually moved along.
    """
    rows = []
    for (n_obs, method), g in raw.groupby(["n_obstacles", "method"], sort=True):
        ok = g[g.success]
        k, n = int(g.success.sum()), len(g)
        lo, hi = wilson_ci(k, n)
        rep = g[g.n_replans > 0]
        rows.append({
            "n_obstacles": n_obs, "method": method, "runs": n, "successes": k,
            "failures": n - k, "completion_rate": k / n, "completion_ci_low": lo,
            "completion_ci_high": hi,
            "collisions": int((g.failure_reason == "collision").sum()),
            "collisions_same_cell": int((g.collision_type == "same_cell").sum()),
            "collisions_swap": int((g.collision_type == "swap").sum()),
            "step_limit_failures": int((g.failure_reason == "step_limit").sum()),
            "path_length_mean": ok.path_length.mean(), "path_length_std": ok.path_length.std(ddof=1),
            "turning_angle_mean": ok.turning_angle.mean(), "turning_angle_std": ok.turning_angle.std(ddof=1),
            "steps_mean": ok.steps.mean(), "steps_std": ok.steps.std(ddof=1),
            "n_valid_metric_obs": len(ok),
            "replans_per_run_mean": g.n_replans.mean(), "replans_per_run_std": g.n_replans.std(ddof=1),
            "runs_with_replans": len(rep), "total_replans": int(g.n_replans.sum()),
            "replan_time_per_event_ms_mean": 1000 * g.replan_time_total.sum() / g.n_replans.sum()
            if g.n_replans.sum() else float("nan"),
            "replan_time_per_run_ms_mean": 1000 * g.replan_time_total.mean(),
            "replan_time_per_run_ms_std": 1000 * g.replan_time_total.std(ddof=1),
            "segment_plan_time_per_run_ms_mean": 1000 * g.segment_plan_time_total.mean(),
            "order_time_s_mean": g.order_time.mean(),
            "exec_time_s_mean": g.exec_time.mean(), "exec_time_s_total": g.exec_time.sum(),
        })
        if "executed_cell_length" in g:     # v2 run tables record the executed cell trajectory too
            rows[-1].update({
                "executed_cell_length_mean": ok.executed_cell_length.mean(),
                "executed_cell_length_std": ok.executed_cell_length.std(ddof=1),
                "executed_cell_turning_mean": ok.executed_cell_turning_deg.mean(),
                "executed_cell_turning_std": ok.executed_cell_turning_deg.std(ddof=1)})
    return pd.DataFrame(rows)


def mcnemar_exact(a_only: int, b_only: int) -> float:
    """Two-sided exact McNemar test (binomial test on the discordant pairs)."""
    n = a_only + b_only
    if n == 0:
        return 1.0
    return float(stats.binomtest(a_only, n, 0.5).pvalue)


def paired_tests(raw: pd.DataFrame) -> pd.DataFrame:
    """Per obstacle count: paired comparison improved vs plain on the same seeds."""
    rows = []
    for n_obs, g in raw.groupby("n_obstacles"):
        imp = g[g.method == "improved"].set_index("seed").sort_index()
        pla = g[g.method == "plain"].set_index("seed").sort_index()
        assert list(imp.index) == list(pla.index), "unpaired seeds"
        both_ok = imp.success & pla.success
        imp_only = int((imp.success & ~pla.success).sum())
        pla_only = int((~imp.success & pla.success).sum())
        row = {"n_obstacles": n_obs, "pairs": len(imp), "both_success": int(both_ok.sum()),
               "improved_only_success": imp_only, "plain_only_success": pla_only,
               "both_fail": int((~imp.success & ~pla.success).sum()),
               "mcnemar_exact_p": mcnemar_exact(imp_only, pla_only)}
        metrics = ["path_length", "turning_angle", "steps", "n_replans"]
        if "executed_cell_length" in g:     # v2: also the executed cell trajectory
            metrics += ["executed_cell_length", "executed_cell_turning_deg"]
        for metric in metrics:
            d = (imp.loc[both_ok, metric] - pla.loc[both_ok, metric]).astype(float)
            row[f"{metric}_mean_diff"] = d.mean() if len(d) else float("nan")
            row[f"{metric}_median_diff"] = d.median() if len(d) else float("nan")
            row[f"{metric}_improved_better"] = int((d < 0).sum())
            row[f"{metric}_ties"] = int((d == 0).sum())
            nz = d[d != 0]
            row[f"{metric}_wilcoxon_p"] = (float(stats.wilcoxon(nz).pvalue)
                                           if len(nz) >= 1 else float("nan"))
        rows.append(row)
    return pd.DataFrame(rows)
