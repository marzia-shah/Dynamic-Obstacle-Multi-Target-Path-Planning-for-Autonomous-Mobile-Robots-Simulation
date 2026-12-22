"""Generate every figure from the SAVED results of one results folder.

    python experiments/make_figures.py [--results DIR]      (default experiments/results_v2)

The results version (from run_metadata.json) is printed and recorded in figures/FIGURES_SOURCE.json,
so the figures can always be traced to the run that produced them.

Writes figures/*.png (light, for the paper/README) and figures/slides/*.png
(dark, for the presentation), plus figures/dynamic_simulation.gif.
No number in any figure is typed in by hand except the published Table 6 values,
which are labelled "published".
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import animation  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.environment import GOAL, START, TARGETS  # noqa: E402
from src.results_io import DEFAULT_RESULTS_DIR, results_version  # noqa: E402

RES = DEFAULT_RESULTS_DIR
if "--results" in sys.argv:
    RES = Path(sys.argv[sys.argv.index("--results") + 1])
VERSION = results_version(RES)
FIG = ROOT / "figures"

# Published Xiang et al. (2022) Table 6 values (not computed here)
PUB = {"path_length": (79.015, 83.113), "turning_angle": (1311.276, 3510.0)}

THEMES = {
    "light": dict(bg="#ffffff", panel="#ffffff", text="#191919", muted="#666666",
                  grid="#e6e6e6", shelf="#3b4252", shelf_edge="#2e3440", wall="#4c566a",
                  floor="#f6f7f9", improved="#257de0", plain="#f47230",
                  obstacle="#6a4ce2", start="#008a17", goal="#191919", target="#f2a600",
                  out=FIG),
    "dark": dict(bg="#11151c", panel="#11151c", text="#efefef", muted="#9c9c9c",
                 grid="#2a303a", shelf="#3a4250", shelf_edge="#4a5363", wall="#2c333e",
                 floor="#171c24", improved="#338ced", plain="#e76624",
                 obstacle="#9887ef", start="#0aac23", goal="#efefef", target="#d28e05",
                 out=FIG / "slides"),
}
LABEL = {"improved": "Improved A* + Greedy", "plain": "Plain A* + Nearest-first"}
SHELF_X = [(9, 16), (22, 29), (35, 42)]
SHELF_Y = [(4, 9), (14, 19), (23, 28), (33, 37), (41, 44)]
WALLS = [(1, 50, 48, 50), (1, 3, 3, 47), (48, 50, 3, 47)]


def style(th):
    plt.rcParams.update({
        "figure.facecolor": th["bg"], "axes.facecolor": th["panel"], "savefig.facecolor": th["bg"],
        "text.color": th["text"], "axes.labelcolor": th["text"], "axes.edgecolor": th["muted"],
        "xtick.color": th["muted"], "ytick.color": th["muted"], "axes.titleweight": "bold",
        "font.family": "DejaVu Sans", "font.size": 11, "axes.titlesize": 14,
        "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
        "axes.grid": False})


def draw_warehouse(ax, th, labels=True, compact=False):
    ax.set_facecolor(th["floor"])
    for x1, x2, y1, y2 in WALLS:
        ax.add_patch(plt.Rectangle((x1 - .5, y1 - .5), x2 - x1 + 1, y2 - y1 + 1,
                                   fc=th["wall"], ec="none", zorder=1))
    for x1, x2 in SHELF_X:
        for y1, y2 in SHELF_Y:
            ax.add_patch(FancyBboxPatch((x1 - .5 + .25, y1 - .5 + .25), x2 - x1 + .5, y2 - y1 + .5,
                                        boxstyle="round,pad=0.25,rounding_size=0.8",
                                        fc=th["shelf"], ec=th["shelf_edge"], lw=1, zorder=1))
    ax.set_xlim(0.5, 50.5)
    ax.set_ylim(0.5, 50.5)
    ax.set_aspect("equal")
    ax.set_xticks([1, 10, 20, 30, 40, 50])
    ax.set_yticks([1, 10, 20, 30, 40, 50])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0, labelsize=8 if compact else 9)
    ms = 9 if compact else 12
    ax.plot(*START, "o", ms=ms, mfc=th["start"], mec=th["bg"], mew=2, zorder=8)
    ax.plot(*GOAL, "*", ms=ms + 8, mfc=th["goal"], mec=th["bg"], mew=1.5, zorder=8)
    for i, t in enumerate(TARGETS, 1):
        ax.plot(*t, "D", ms=ms - 2, mfc=th["target"], mec=th["bg"], mew=1.5, zorder=8)
        if labels:
            ax.annotate(f"T{i}", t, xytext=(7, 5), textcoords="offset points", fontsize=9,
                        fontweight="bold", color=th["text"], zorder=9)
    if labels:
        ax.annotate("Start (1,1)", START, xytext=(8, 6), textcoords="offset points",
                    fontsize=9, fontweight="bold", color=th["text"], zorder=9)
        ax.annotate("Goal (47,47)", GOAL, xytext=(-14, -16), textcoords="offset points",
                    fontsize=9, fontweight="bold", color=th["text"], ha="right", zorder=9)


def legend_handles(th, extra=()):
    h = [Line2D([], [], marker="o", ls="", mfc=th["start"], mec="none", ms=9, label="Start"),
         Line2D([], [], marker="D", ls="", mfc=th["target"], mec="none", ms=8, label="Intermediate target"),
         Line2D([], [], marker="*", ls="", mfc=th["goal"], mec="none", ms=14, label="Final goal")]
    return list(extra) + h


def save(fig, th, name):
    th["out"].mkdir(parents=True, exist_ok=True)
    fig.savefig(th["out"] / name, dpi=200, bbox_inches="tight")
    plt.close(fig)


def parse_route(s):
    return [tuple(map(int, p.split("-"))) for p in s.split(";")]


# ------------------------------------------------------------------ 1. environment
def fig_environment(th):
    fig, ax = plt.subplots(figsize=(7, 7))
    draw_warehouse(ax, th)
    ax.set_title("Warehouse environment (recreated Fig. 5 / Map 3, 50 × 50)", loc="left")
    for i, t in enumerate(TARGETS, 1):
        ax.annotate(f"{t}", t, xytext=(7, -10), textcoords="offset points", fontsize=7.5,
                    color=th["muted"], zorder=9)
    hs = legend_handles(th, [plt.Rectangle((0, 0), 1, 1, fc=th["shelf"], label="Static obstacle (shelf / wall)")])
    ax.legend(handles=hs, loc="upper center", bbox_to_anchor=(0.5, -0.05), ncol=2, fontsize=9)
    save(fig, th, "01_environment.png")


# ------------------------------------------------------------------ 2. static paths
def fig_static(th, st):
    fig, axes = plt.subplots(1, 2, figsize=(13, 7))
    for ax, method in zip(axes, ["improved", "plain"]):
        r = st[(st.method == method) & (st.repeat == 0)].iloc[0]
        pts = np.array(parse_route(r.route))
        draw_warehouse(ax, th, compact=True)
        ax.plot(pts[:, 0], pts[:, 1], color=th[method], lw=2.6, zorder=5, solid_capstyle="round")
        if method == "improved":
            ax.plot(pts[1:-1, 0], pts[1:-1, 1], "o", ms=4.5, color=th[method], mec=th["bg"], zorder=6)
        ax.set_title(LABEL[method], loc="left", color=th["text"])
        txt = (f"Path length  {r.path_length:.3f}\n"
               f"Turning angle  {r.turning_angle_deg:.1f}°\n"
               f"Turns  {r.n_turns}    Nodes (final route)  {r.final_route_planning_nodes_expanded}")
        ax.text(0.03, 0.97, txt, transform=ax.transAxes, va="top", fontsize=9.5, color=th["text"],
                bbox=dict(boxstyle="round,pad=0.5", fc=th["bg"], ec=th[method], lw=1.5), zorder=10)
    fig.suptitle("Static reproduction of Fig. 5: same targets, same order (T1 → T2 → T3 → T4 → Goal)",
                 x=0.06, ha="left", fontsize=15, fontweight="bold")
    save(fig, th, "02_static_paths.png")


def fig_table6(th, sts):
    """Published Table 6 vs this reproduction (path length, turning angle)."""
    ours = sts.set_index("method")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    specs = [("path_length", "Path length, waypoint polyline (grid units)", "path_length"),
             ("turning_angle", "Total turning angle, waypoint polyline (deg)", "turning_angle_deg")]
    for ax, (key, title, col) in zip(axes, specs):
        groups = ["Paper's method\n(improved A* + greedy)", "Comparison method"]
        pub = PUB[key]
        mine = (ours.loc["improved", col], ours.loc["plain", col])
        x = np.arange(2)
        w = 0.36
        b1 = ax.bar(x - w / 2 - 0.01, pub, w, color=th["muted"], alpha=0.55, label="Published (Table 6)")
        b2 = ax.bar(x + w / 2 + 0.01, mine, w, color=[th["improved"], th["plain"]],
                    label="This reproduction")
        for bars in (b1, b2):
            for b in bars:
                ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{b.get_height():,.1f}",
                        ha="center", va="bottom", fontsize=9.5, color=th["text"])
        ax.set_xticks(x, groups, fontsize=9.5)
        ax.set_title(title, loc="left")
        ax.yaxis.grid(True, color=th["grid"])
        ax.set_axisbelow(True)
        ax.tick_params(axis="x", length=0)
    fig.text(0.5, -0.04, "Comparison method: published = Ref. 38 (Wang et al.); "
             "this reproduction = my plain A* + nearest-first baseline (a different method).",
             fontsize=9, color=th["muted"], ha="center")
    hs = [plt.Rectangle((0, 0), 1, 1, fc=th["muted"], alpha=.55, label="Published (Xiang et al., Table 6)"),
          plt.Rectangle((0, 0), 1, 1, fc=th["improved"], label="Reproduced: improved A* + greedy"),
          plt.Rectangle((0, 0), 1, 1, fc=th["plain"], label="Reproduced: plain A* + nearest-first")]
    fig.legend(handles=hs, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.06), fontsize=9.5)
    fig.tight_layout()
    save(fig, th, "03_table6_comparison.png")


# ------------------------------------------------------------------ dynamic views
def load_examples():
    with open(RES / "example_runs.json") as f:
        return json.load(f)


def trace_until(run, t):
    """Executed waypoint polyline up to time t (trace points are cells the robot occupied)."""
    cells = [tuple(c) for c in run["robot_cells"]]
    first = {}
    for i, c in enumerate(cells):
        first.setdefault(c, i)
    pts, last = [], -1
    for p in run["trace"]:
        # waypoints are visited in order; take the first visit after the previous one
        idx = next((i for i in range(last + 1, len(cells)) if cells[i] == tuple(p)), None)
        if idx is None or idx > t:
            break
        pts.append(p)
        last = idx
    pts.append(list(cells[t]))
    return np.array(pts)


def fig_dynamic_snapshots(th, ex, n_obs, seed, method="improved"):
    run = ex[f"{n_obs}_{seed}_{method}"]
    obs = ex[f"{n_obs}_{seed}_obstacles"]
    cells = np.array(run["robot_cells"])
    T = len(cells) - 1
    frames = sorted(set([0, T // 3, 2 * T // 3, T]))
    fig, axes = plt.subplots(1, len(frames), figsize=(4.4 * len(frames), 4.9))
    for ax, t in zip(axes, frames):
        draw_warehouse(ax, th, labels=False, compact=True)
        tp = trace_until(run, t)
        ax.plot(tp[:, 0], tp[:, 1], color=th[method], lw=2.4, zorder=5)
        o = np.array(obs[t])
        lo = max(0, t - 8)
        for j in range(len(o)):
            tail = np.array([obs[s][j] for s in range(lo, t + 1)])
            ax.plot(tail[:, 0], tail[:, 1], color=th["obstacle"], lw=1.2, alpha=.45, zorder=6)
        ax.scatter(o[:, 0], o[:, 1], s=60, color=th["obstacle"], edgecolor=th["bg"], lw=1.2, zorder=7)
        ax.plot(*cells[t], "o", ms=11, mfc=th[method], mec="white", mew=2, zorder=9)
        rc = [c for c in run["replan_cells"]]
        for c in rc:
            if any((cells[:t + 1] == c).all(1)):
                ax.plot(*c, "X", ms=10, color=th["text"], zorder=9)
        ax.set_title(f"t = {t}", loc="left", fontsize=12)
    hs = [Line2D([], [], color=th[method], lw=2.2, label=f"Robot trail ({LABEL[method]})"),
          Line2D([], [], marker="o", ls="", mfc=th["obstacle"], mec="none", ms=8, label="Moving obstacle (+ recent trail)"),
          Line2D([], [], marker="X", ls="", color=th["text"], ms=9, label="Replanning event")]
    fig.legend(handles=legend_handles(th, hs), loc="lower center", ncol=6, fontsize=9,
               bbox_to_anchor=(0.5, -0.04))
    status = "completed" if run["success"] else f"failed ({run['failure_reason']})"
    fig.suptitle(f"Dynamic simulation, {n_obs} moving obstacles, seed {seed}: robot {status} in {run['steps']} steps",
                 x=0.03, ha="left", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    save(fig, th, "04_dynamic_snapshots.png")


def fig_dynamic_paired(th, ex, n_obs, seed):
    obs = ex[f"{n_obs}_{seed}_obstacles"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 7))
    for ax, method in zip(axes, ["improved", "plain"]):
        run = ex[f"{n_obs}_{seed}_{method}"]
        cells = np.array(run["robot_cells"])
        trace = np.array(run["trace"])
        T = len(cells) - 1
        draw_warehouse(ax, th, compact=True)
        for j in range(n_obs):
            tr = np.array([obs[s][j] for s in range(T + 1)])
            ax.plot(tr[:, 0], tr[:, 1], color=th["obstacle"], lw=1, alpha=.35, zorder=4)
            ax.plot(*tr[-1], "o", ms=7, mfc=th["obstacle"], mec=th["bg"], zorder=7)
        ax.plot(trace[:, 0], trace[:, 1], color=th[method], lw=2.6, zorder=6)
        for c in run["replan_cells"]:
            ax.plot(*c, "X", ms=11, color=th["text"], zorder=9)
        status = "✓ completed" if run["success"] else f"✗ {run['failure_reason']}"
        ax.set_title(f"{LABEL[method]}  ·  {status}  ·  {run['steps']} steps", loc="left", fontsize=12.5)
    hs = [Line2D([], [], color=th["improved"], lw=2.6, label="Improved A* + Greedy (executed path)"),
          Line2D([], [], color=th["plain"], lw=2.6, label="Plain A* + Nearest-first (executed path)"),
          Line2D([], [], color=th["obstacle"], lw=1.2, alpha=.6, label="Obstacle trajectories (identical in both)"),
          Line2D([], [], marker="X", ls="", color=th["text"], ms=9, label="Replanning event")]
    fig.legend(handles=hs, loc="lower center", ncol=4, fontsize=9.5, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(f"Paired scenario: {n_obs} moving obstacles, seed {seed} — both robots face the same obstacle motion",
                 x=0.05, ha="left", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    save(fig, th, "05_dynamic_paired_paths.png")


# ------------------------------------------------------------------ result charts
def _strip(ax, th, raw, col, ylabel, title, ref=None, scale=1.0, success_only=True):
    counts = sorted(raw.n_obstacles.unique())
    rng = np.random.default_rng(0)
    for i, n in enumerate(counts):
        for k, (method, off) in enumerate([("improved", -0.18), ("plain", 0.18)]):
            g = raw[(raw.n_obstacles == n) & (raw.method == method)]
            if success_only:
                g = g[g.success]
            v = g[col].to_numpy(float) * scale
            v = v[~np.isnan(v)]
            x = i + off + rng.uniform(-0.07, 0.07, len(v))
            ax.scatter(x, v, s=22, color=th[method], alpha=.45, edgecolor="none", zorder=3)
            if len(v):
                m, s = v.mean(), (v.std(ddof=1) if len(v) > 1 else 0)
                lo_err = min(s, m - v.min()) if v.min() >= 0 else s   # never below the data floor
                ax.errorbar(i + off, m, yerr=[[lo_err], [s]], fmt="o", ms=9, color=th[method], mec=th["bg"],
                            mew=1.5, elinewidth=2, capsize=5, zorder=5)
                ax.annotate(f"{m:.1f}\n(n={len(v)})", (i + off, m), xytext=(14 if k else -14, 0),
                            textcoords="offset points", ha="left" if k else "right", va="center",
                            fontsize=8.5, color=th["text"])
    if ref is not None:
        for method, val in ref.items():
            ax.axhline(val, color=th[method], ls=":", lw=1.3, alpha=.8, zorder=1)
    ax.set_xticks(range(len(counts)), [f"{n} obstacles" for n in counts])
    ax.set_xlim(-0.7, len(counts) - 0.3)
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left")
    ax.yaxis.grid(True, color=th["grid"])
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", length=0)


def _method_legend(fig_or_ax, th, extra=()):
    hs = [Line2D([], [], marker="o", ls="", color=th[m], ms=9, label=LABEL[m]) for m in ("improved", "plain")]
    return fig_or_ax.legend(handles=hs + list(extra), loc="upper left", fontsize=9.5, ncol=1)


def fig_metric(th, raw, sts, col, ylabel, title, fname, static_col):
    fig, ax = plt.subplots(figsize=(9, 5.6))
    ref = {m: sts.set_index("method").loc[m, static_col] for m in ("improved", "plain")}
    _strip(ax, th, raw, col, ylabel, title, ref=ref)
    _method_legend(ax, th, [Line2D([], [], color=th["muted"], ls=":", label="Static route (0 obstacles)")])
    ax.text(0, -0.13, "Dots: individual successful runs. Marker ± bar: mean ± SD over successful runs (n shown).",
            transform=ax.transAxes, fontsize=8.5, color=th["muted"])
    save(fig, th, fname)


def fig_completion(th, summ):
    counts = sorted(summ.n_obstacles.unique())
    fig, ax = plt.subplots(figsize=(9, 5.6))
    w = 0.36
    for k, method in enumerate(["improved", "plain"]):
        g = summ[summ.method == method].set_index("n_obstacles").loc[counts]
        x = np.arange(len(counts)) + (k - 0.5) * (w + 0.02)
        rate = g.completion_rate.to_numpy() * 100
        lo = rate - g.completion_ci_low.to_numpy() * 100
        hi = g.completion_ci_high.to_numpy() * 100 - rate
        ax.bar(x, rate, w, color=th[method], label=LABEL[method], zorder=3)
        ax.errorbar(x, rate, yerr=[lo, hi], fmt="none", ecolor=th["text"], elinewidth=1.2, capsize=4, zorder=4)
        for xi, r, s, n in zip(x, rate, g.successes, g.runs):
            ax.text(xi, 4, f"{r:.0f}%\n{s}/{n}", ha="center", va="bottom", fontsize=9.5,
                    color="white", fontweight="bold", zorder=5)
    ax.set_xticks(range(len(counts)), [f"{n} obstacles" for n in counts])
    ax.set_ylim(0, 105)
    ax.set_ylabel("Task-completion rate (%)")
    ax.set_title("Task-completion rate (all targets + goal, no collision)", loc="left")
    ax.yaxis.grid(True, color=th["grid"])
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", length=0)
    ax.legend(loc="upper right", fontsize=9.5)
    ax.text(0, -0.13, "Error bars: 95% Wilson confidence interval. Failed runs are included in the denominator.",
            transform=ax.transAxes, fontsize=8.5, color=th["muted"])
    save(fig, th, "08_completion_rate.png")


def fig_replanning(th, raw, summ):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.6))
    _strip(axes[0], th, raw, "n_replans", "Replanning events per run",
           "Replanning events per run (all runs)", success_only=False)
    _method_legend(axes[0], th)
    rp = raw[raw.n_replans > 0].copy()
    rp["ms_per_event"] = 1000 * rp.replan_time_total / rp.n_replans
    _strip(axes[1], th, rp, "ms_per_event", "Wall-clock time per replanning event (ms)",
           "Replanning time per event (runs with ≥ 1 replan)", success_only=False)
    axes[1].set_yscale("log")
    axes[1].text(0, -0.13, "Measured on this machine (see experiments/results/environment.json); log scale.",
                 transform=axes[1].transAxes, fontsize=8.5, color=th["muted"])
    fig.tight_layout()
    save(fig, th, "09_replanning.png")


def fig_outcomes(th, summ):
    counts = sorted(summ.n_obstacles.unique())
    fig, ax = plt.subplots(figsize=(10, 4.4))
    labels, ok, col, lim = [], [], [], []
    for n in counts:
        for m in ("improved", "plain"):
            r = summ[(summ.n_obstacles == n) & (summ.method == m)].iloc[0]
            labels.append(f"{n} obs · {'Improved' if m == 'improved' else 'Plain'}")
            ok.append(r.successes)
            col.append(r.collisions)
            lim.append(r.step_limit_failures)
    y = np.arange(len(labels))[::-1]
    ax.barh(y, ok, color=th["improved"], height=.62, label="Completed")
    ax.barh(y, col, left=ok, color=th["plain"], height=.62, label="Collision")
    ax.barh(y, lim, left=np.add(ok, col), color=th["muted"], height=.62, label="500-step limit")
    for yi, a, b in zip(y, ok, col):
        ax.text(a / 2, yi, str(a), ha="center", va="center", color="white", fontsize=9, fontweight="bold")
        if b:
            ax.text(a + b / 2, yi, str(b), ha="center", va="center", color="white", fontsize=9, fontweight="bold")
    ax.set_yticks(y, labels, fontsize=9.5)
    ax.set_xlim(0, 30)
    ax.set_xlabel("Runs (out of 30)")
    ax.set_title("Run outcomes per condition", loc="left")
    ax.legend(loc="lower center", ncol=3, bbox_to_anchor=(0.5, 1.02), fontsize=9.5)
    ax.tick_params(axis="y", length=0)
    save(fig, th, "10_run_outcomes.png")


# ------------------------------------------------------------------ two path definitions
def fig_path_definitions(th):
    """Waypoint polyline (geometric) vs executed cell trajectory (actual movement)."""
    sup = pd.read_csv(RES / "supplementary_executed_metrics.csv")
    ctl = pd.read_csv(RES / "supplementary_control_0_obstacles.csv")
    ok = sup[sup.success]
    counts = [0, 3, 6, 10]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.4))
    specs = [("waypoint_polyline_length", "executed_cell_length", "Path length (grid units)"),
             ("waypoint_polyline_turning_deg", "executed_cell_turning_deg", "Total turning angle (deg)")]
    w = 0.26
    for ax, (wp, cell, title) in zip(axes, specs):
        series = [("Improved: waypoint polyline (geometric)", "improved", wp, dict(color=th["improved"])),
                  ("Improved: executed cells (actual movement)", "improved", cell,
                   dict(color=th["panel"], edgecolor=th["improved"], hatch="////", linewidth=1.5)),
                  ("Plain A*: line = cells", "plain", wp, dict(color=th["plain"]))]
        for k, (lab, meth, col, kw) in enumerate(series):
            vals = []
            for n in counts:
                src = ctl if n == 0 else ok[ok.n_obstacles == n]
                vals.append(src[src.method == meth][col].mean())
            x = np.arange(len(counts)) + (k - 1) * (w + 0.02)
            ax.bar(x, vals, w, label=lab, zorder=3, **kw)
            for xi, v in zip(x, vals):
                ax.text(xi, v, f"{v:.0f}" if v > 200 else f"{v:.1f}", ha="center", va="bottom",
                        fontsize=8.5, color=th["text"])
        ax.set_xticks(range(len(counts)), ["static (0)", "3 obstacles", "6 obstacles", "10 obstacles"])
        ax.set_title(title, loc="left")
        ax.yaxis.grid(True, color=th["grid"])
        ax.set_axisbelow(True)
        ax.tick_params(axis="x", length=0)
    hs, ls = axes[0].get_legend_handles_labels()
    fig.legend(hs, ls, loc="upper center", bbox_to_anchor=(0.5, 0.93), ncol=3, fontsize=9.5, frameon=False)
    fig.suptitle("Two ways to measure the same runs: the smoothed waypoint line vs the cells the grid robot steps through",
                 x=0.02, ha="left", fontsize=13.5, fontweight="bold")
    fig.text(0.02, -0.03, "Means over successful runs (0 obstacles = deterministic control run). "
             "Plain A*'s waypoints are its cells, so both definitions coincide for it.",
             fontsize=9, color=th["muted"])
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    save(fig, th, "11_path_definitions.png")


# ------------------------------------------------------------------ animation
def make_gif(ex, n_obs, seed, th, fname):
    style(th)
    obs = ex[f"{n_obs}_{seed}_obstacles"]
    runs = {m: ex[f"{n_obs}_{seed}_{m}"] for m in ("improved", "plain")}
    cells = {m: np.array(r["robot_cells"]) for m, r in runs.items()}
    T = max(len(c) for c in cells.values()) - 1
    fig, axes = plt.subplots(1, 2, figsize=(11, 6))
    arts = {}
    for ax, m in zip(axes, ("improved", "plain")):
        draw_warehouse(ax, th, labels=False, compact=True)
        ax.set_title(LABEL[m], loc="left", fontsize=12, color=th[m])
        trail, = ax.plot([], [], color=th[m], lw=2.4, zorder=5)
        robot, = ax.plot([], [], "o", ms=11, mfc=th[m], mec="white", mew=2, zorder=9)
        ob = ax.scatter([], [], s=55, color=th["obstacle"], edgecolor=th["bg"], zorder=7)
        status = ax.text(0.03, 0.97, "", transform=ax.transAxes, va="top", fontsize=10,
                         color=th["text"], bbox=dict(boxstyle="round", fc=th["bg"], ec=th[m]), zorder=10)
        arts[m] = (trail, robot, ob, status)
    sup = fig.suptitle("", x=0.03, ha="left", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))

    def update(t):
        o = np.array(obs[min(t, len(obs) - 1)])
        for m in ("improved", "plain"):
            c = cells[m]
            tt = min(t, len(c) - 1)
            trail, robot, ob, status = arts[m]
            tp = trace_until(runs[m], tt)
            trail.set_data(tp[:, 0], tp[:, 1])
            robot.set_data([c[tt, 0]], [c[tt, 1]])
            ob.set_offsets(np.array(obs[min(tt, len(obs) - 1)]))
            done = tt == len(c) - 1
            r = runs[m]
            msg = f"step {tt}"
            if done:
                msg += "  ✓ all targets reached" if r["success"] else f"  ✗ {r['failure_reason']}"
                robot.set_mfc(th[m] if r["success"] else "#ec4647")
            status.set_text(msg)
        sup.set_text(f"{n_obs} moving obstacles · seed {seed} · identical obstacle motion · "
                     f"trail = waypoint polyline, dot = robot cell")
        return []

    frames = list(range(T + 1)) + [T] * 12
    ani = animation.FuncAnimation(fig, update, frames=frames, interval=110)
    th["out"].mkdir(parents=True, exist_ok=True)
    ani.save(th["out"] / fname, writer=animation.PillowWriter(fps=9), dpi=90)
    plt.close(fig)


def pick_examples(raw):
    """Choose illustrative seeds from the saved results (rule-based, not by hand)."""
    r10 = raw[raw.n_obstacles == 10].pivot(index="seed", columns="method", values=["success", "n_replans"])
    both = r10[(r10["success"]["improved"]) & (r10["success"]["plain"])]
    both = both.assign(rep=both["n_replans"]["improved"] + both["n_replans"]["plain"]).sort_values("rep", ascending=False)
    snap_seed = int(both.index[0])                          # both succeed, most replanning
    disc = r10[r10["success"]["improved"] != r10["success"]["plain"]]
    imp_wins = disc[disc["success"]["improved"]]
    pla_wins = disc[disc["success"]["plain"]]
    gif_seed = int(imp_wins.index[0]) if len(imp_wins) else snap_seed   # improved succeeds, plain fails
    gif_seed_b = int(pla_wins.index[0]) if len(pla_wins) else snap_seed  # plain succeeds, improved fails
    return snap_seed, gif_seed, gif_seed_b


def main():
    if "--only-path-definitions" in sys.argv:
        for th in THEMES.values():
            style(th)
            fig_path_definitions(th)
        print("figure 11 written")
        return
    print(f"figures from {RES} (results version {VERSION})")
    raw = pd.read_csv(RES / "dynamic_runs_raw.csv")
    summ = pd.read_csv(RES / "dynamic_summary.csv")
    st = pd.read_csv(RES / "static_benchmark_runs.csv")
    sts = pd.read_csv(RES / "static_benchmark_summary.csv")
    ex = load_examples()
    snap_seed, gif_seed, gif_seed_b = pick_examples(raw)
    print("snapshot seed (10 obstacles):", snap_seed, " paired/GIF seeds:", gif_seed, gif_seed_b)
    for name, th in THEMES.items():
        style(th)
        fig_environment(th)
        fig_static(th, st)
        fig_table6(th, sts)
        fig_dynamic_snapshots(th, ex, 10, snap_seed)
        fig_dynamic_paired(th, ex, 10, gif_seed)
        fig_metric(th, raw, sts, "path_length", "Path length, waypoint line (grid units)",
                   "Waypoint-polyline path length vs. number of moving obstacles", "06_path_length.png",
                   "path_length")
        fig_metric(th, raw, sts, "turning_angle", "Total turning angle, waypoint line (deg)",
                   "Waypoint-polyline turning angle vs. number of moving obstacles", "07_turning_angle.png",
                   "turning_angle_deg")
        fig_completion(th, summ)
        fig_replanning(th, raw, summ)
        fig_outcomes(th, summ)
        if (RES / "supplementary_executed_metrics.csv").exists():
            fig_path_definitions(th)
        print("figures written:", th["out"])
    (FIG / "FIGURES_SOURCE.json").write_text(json.dumps(
        {"results_folder": str(RES.relative_to(ROOT)) if RES.is_relative_to(ROOT) else str(RES),
         "results_version": VERSION, "snapshot_seed_10_obstacles": snap_seed,
         "gif_seeds_10_obstacles": {"improved_wins": gif_seed, "plain_wins": gif_seed_b,
                                    "both_succeed": snap_seed}}, indent=2))
    make_gif(ex, 10, gif_seed, THEMES["dark"], fname="dynamic_simulation_improved_wins.gif")
    make_gif(ex, 10, gif_seed_b, THEMES["dark"], fname="dynamic_simulation_plain_wins.gif")
    make_gif(ex, 10, snap_seed, THEMES["dark"], fname="dynamic_simulation_both_succeed.gif")
    print("GIFs written")


if __name__ == "__main__":
    main()
