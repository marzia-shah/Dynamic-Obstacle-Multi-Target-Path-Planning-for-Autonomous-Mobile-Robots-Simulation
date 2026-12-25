"""Write paper/generated/*.tex (tables + \\newcommand macros) from the saved CSVs.

    python experiments/export_paper_numbers.py [--results DIR]   (default experiments/results_v2)

Every measured number in the paper is read from one results folder by this script; its results
version is written into the macro ResultsVersion.
The only typed-in numbers are the published Table 6 values (labelled as published).
"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.results_io import DEFAULT_RESULTS_DIR, results_version  # noqa: E402

RES = DEFAULT_RESULTS_DIR
if "--results" in sys.argv:
    RES = Path(sys.argv[sys.argv.index("--results") + 1])
OUT = ROOT / "paper" / "generated"
OUT.mkdir(parents=True, exist_ok=True)

PUB = {"path_length": (79.015, 83.113), "turning": (1311.276, 3510.0), "nodes": (207, 250),
       "time": (1.686, 1.470)}

sts = pd.read_csv(RES / "static_benchmark_summary.csv").set_index("method")
summ = pd.read_csv(RES / "dynamic_summary.csv")
pt = pd.read_csv(RES / "dynamic_paired_tests.csv").set_index("n_obstacles")
raw = pd.read_csv(RES / "dynamic_runs_raw.csv")
env = json.loads((RES / "environment.json").read_text())

macros = {}


def m(name, value):
    macros[name] = value


imp, pla = sts.loc["improved"], sts.loc["plain"]
m("ResultsVersion", results_version(RES))
m("StatImpLen", f"{imp.path_length:.3f}")
m("StatPlaLen", f"{pla.path_length:.3f}")
m("StatImpTurn", f"{imp.turning_angle_deg:.1f}")
m("StatPlaTurn", f"{pla.turning_angle_deg:.1f}")
m("StatImpInterior", f"{imp.interior_angle_sum_deg:.1f}")
m("StatPlaInterior", f"{pla.interior_angle_sum_deg:.1f}")
m("StatImpDoubleTurn", f"{2 * imp.turning_angle_deg:.1f}")
m("StatPlaDoubleTurn", f"{2 * pla.turning_angle_deg:.1f}")
m("StatImpTurns", f"{int(imp.n_turns)}")
m("StatPlaTurns", f"{int(pla.n_turns)}")
m("StatImpNodes", f"{int(imp.final_route_planning_nodes_expanded)}")          # final route only
m("StatPlaNodes", f"{int(pla.final_route_planning_nodes_expanded)}")
m("StatImpNodesTotal", f"{imp.total_nodes_expanded_including_greedy_evaluation:.0f}")  # incl. greedy evaluation (mean)
_st = pd.read_csv(RES / "static_benchmark_runs.csv")
_tot = _st[_st.method == "improved"].total_nodes_expanded_including_greedy_evaluation
m("StatImpNodesTotalMin", f"{_tot.min()}")
m("StatImpNodesTotalMax", f"{_tot.max()}")
m("StatImpGreedyNodes", f"{imp.greedy_evaluation_nodes_expanded:.0f}")
m("StatImpSearchCalls", f"{int(imp.total_search_calls)}")
_pr = pd.read_csv(RES / "improved_astar_properties.csv")       # check_improved_astar_properties.py
m("HpSegViol", f"{int((_pr.admissibility_violations > 0).sum())}")
m("HpMaxOver", f"{_pr.max_overestimate.max():.2f}")
m("HpSegOptimal", f"{int((_pr.raw_path_excess_pct.abs() < 1e-9).sum())}")
m("StatImpTime", f"{imp.planning_time_s_mean:.3f}")
m("StatImpTimeSd", f"{imp.planning_time_s_std:.3f}")
m("StatPlaTimeMs", f"{1000 * pla.planning_time_s_mean:.2f}")
m("StatLenDiffPct", f"{100 * (imp.path_length - PUB['path_length'][0]) / PUB['path_length'][0]:.2f}")
m("StatLenRed", f"{100 * (pla.path_length - imp.path_length) / pla.path_length:.2f}")
m("StatTurnRed", f"{100 * (pla.turning_angle_deg - imp.turning_angle_deg) / pla.turning_angle_deg:.1f}")
m("StatImpDoubleTurnDiff", f"{100 * (2 * imp.turning_angle_deg - PUB['turning'][0]) / PUB['turning'][0]:.2f}")
m("StatImpInteriorDiff", f"{100 * (imp.interior_angle_sum_deg - PUB['turning'][0]) / PUB['turning'][0]:.1f}")
m("Repeats", f"{int(imp.repeats)}")
m("CPU", env.get("cpu_model", env.get("processor", "unknown")).replace("(R)", "").replace("@", "at"))
m("PyVer", env["python"])
m("NRuns", f"{len(raw)}")
m("NPairs", f"{len(raw) // 2}")
m("TotalCollisions", f"{int((raw.failure_reason == 'collision').sum())}")
m("TotalStepLimit", f"{int((raw.failure_reason == 'step_limit').sum())}")
m("TotalSwaps", f"{int((raw.collision_type == 'swap').sum())}")
m("ExecTotal", f"{raw.exec_time.sum() + raw.order_time.sum():.1f}")

S = summ.set_index(["n_obstacles", "method"])
words = {3: "Three", 6: "Six", 10: "Ten"}
for n in (3, 6, 10):
    for meth, tag in (("improved", "Imp"), ("plain", "Pla")):
        r = S.loc[(n, meth)]
        w = words[n]
        m(f"Succ{tag}{w}", f"{int(r.successes)}")
        m(f"Rate{tag}{w}", f"{100 * r.completion_rate:.1f}")
        m(f"Len{tag}{w}", f"{r.path_length_mean:.2f}")
        m(f"Turn{tag}{w}", f"{r.turning_angle_mean:.1f}")
        m(f"Coll{tag}{w}", f"{int(r.collisions)}")
        m(f"Rep{tag}{w}", f"{r.replans_per_run_mean:.2f}")
        m(f"RepMs{tag}{w}", f"{r.replan_time_per_event_ms_mean:.2f}")
        m(f"Steps{tag}{w}", f"{r.steps_mean:.1f}")
    p = pt.loc[n]
    m(f"McN{words[n]}", f"{p.mcnemar_exact_p:.3f}")
    m(f"Both{words[n]}", f"{int(p.both_success)}")
    m(f"ImpOnly{words[n]}", f"{int(p.improved_only_success)}")
    m(f"PlaOnly{words[n]}", f"{int(p.plain_only_success)}")
    m(f"LenDiff{words[n]}", f"{p.path_length_mean_diff:.2f}")
    m(f"TurnDiff{words[n]}", f"{p.turning_angle_mean_diff:.1f}")
    m(f"StepDiff{words[n]}", f"{p.steps_mean_diff:.1f}")
    m(f"LenP{words[n]}", f"{p.path_length_wilcoxon_p:.1e}".replace("e-0", "e-"))
    m(f"LenBetter{words[n]}", f"{int(p.path_length_improved_better)}")

rep = raw[raw.n_replans > 0]
m("RepMsImpMin", f"{1000 * (rep[rep.method == 'improved'].replan_time_total / rep[rep.method == 'improved'].n_replans).min():.2f}")
m("RepMsImpMax", f"{1000 * (rep[rep.method == 'improved'].replan_time_total / rep[rep.method == 'improved'].n_replans).max():.2f}")
m("OrderTime", f"{raw[raw.method == 'improved'].order_time.mean():.3f}")

# ---- executed-cell metric (actual movement), computed from the saved trajectories
from scipy import stats  # noqa: E402
sup = pd.read_csv(RES / "supplementary_executed_metrics.csv")
ctl = pd.read_csv(RES / "supplementary_control_0_obstacles.csv").set_index("method")
m("CtlImpCellLen", f"{ctl.loc['improved', 'executed_cell_length']:.2f}")
m("CtlImpCellTurn", f"{ctl.loc['improved', 'executed_cell_turning_deg']:.0f}")
m("CtlPlaCellLen", f"{ctl.loc['plain', 'executed_cell_length']:.2f}")
m("CtlImpSteps", f"{int(ctl.loc['improved', 'steps'])}")
m("CtlPlaSteps", f"{int(ctl.loc['plain', 'steps'])}")
cell_rows, cell_p = [], {}
for n in (3, 6, 10):
    g = sup[sup.n_obstacles == n]
    i = g[g.method == "improved"].set_index("seed")
    p_ = g[g.method == "plain"].set_index("seed")
    both = i.success & p_.success
    dl = i.loc[both, "executed_cell_length"] - p_.loc[both, "executed_cell_length"]
    dt = i.loc[both, "executed_cell_turning_deg"] - p_.loc[both, "executed_cell_turning_deg"]
    pl = stats.wilcoxon(dl[dl != 0]).pvalue
    w = words[n]
    m(f"CellLenDiff{w}", f"{dl.mean():.2f}")
    m(f"CellTurnDiff{w}", f"{dt.mean():.0f}")
    m(f"CellLenP{w}", f"{pl:.1e}".replace("e-0", "e-"))
    m(f"CellImpWorse{w}", f"{int((dl > 0).sum())}")
    oi, op = i[i.success], p_[p_.success]
    cell_rows.append(
        f"{n} & {oi.waypoint_polyline_length.mean():.2f} & {oi.executed_cell_length.mean():.2f} & "
        f"{op.executed_cell_length.mean():.2f} & {oi.waypoint_polyline_turning_deg.mean():.0f} & "
        f"{oi.executed_cell_turning_deg.mean():.0f} & {op.executed_cell_turning_deg.mean():.0f} & "
        f"{dl.mean():+.2f} & {dt.mean():+.0f} \\\\")
t4 = r"""\begin{table}[t]
\caption{Two path representations in the dynamic runs (means over successful runs). WP = executed waypoint polyline (geometric, the paper's definition); Cells = executed cell trajectory (the movement the grid robot actually performs). For plain A* both are identical.}
\label{tab:cells}
\centering\scriptsize
\setlength{\tabcolsep}{2.4pt}
\begin{tabular}{rrrrrrrrr}
\toprule
 & \multicolumn{3}{c}{Path length} & \multicolumn{3}{c}{Turning (deg)} & \multicolumn{2}{c}{Paired $\Delta$ (cells)} \\
\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-9}
Obst. & Impr.\,WP & Impr.\,Cells & Plain & Impr.\,WP & Impr.\,Cells & Plain & len & turn \\
\midrule
""" + f"0 & {ctl.loc['improved','waypoint_polyline_length']:.2f} & {ctl.loc['improved','executed_cell_length']:.2f} & {ctl.loc['plain','executed_cell_length']:.2f} & {ctl.loc['improved','waypoint_polyline_turning_deg']:.0f} & {ctl.loc['improved','executed_cell_turning_deg']:.0f} & {ctl.loc['plain','executed_cell_turning_deg']:.0f} & -- & -- \\\\\n" + "\n".join(cell_rows) + r"""
\bottomrule
\end{tabular}
\\[2pt]\raggedright\scriptsize Paired $\Delta$ = improved $-$ plain on seeds where both succeeded; positive = improved longer / turns more.
\end{table}
"""
(OUT / "table_cells.tex").write_text(t4)

with open(OUT / "macros.tex", "w") as f:
    f.write("% AUTO-GENERATED by experiments/export_paper_numbers.py -- do not edit\n")
    for k, v in macros.items():
        f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")

# ---- Table I: published vs reproduced (static)
t1 = r"""\begin{table}[t]
\caption{Static Fig.~5 scenario: published Table~6 values vs.\ this reproduction}
\label{tab:static}
\centering\footnotesize
\setlength{\tabcolsep}{1.6pt}
\begin{tabular}{lrrrr}
\toprule
 & \multicolumn{2}{c}{Paper's method} & \multicolumn{2}{c}{Comparison} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}
Metric & Publ. & Mine & Publ.\ (Ref.~38) & Mine (plain A*) \\
\midrule
""" + \
    f"Path length & 79.015 & {imp.path_length:.3f} & 83.113 & {pla.path_length:.3f} \\\\\n" + \
    f"Turning (deg) & 1311.276 & {imp.turning_angle_deg:.1f} & 3510 & {pla.turning_angle_deg:.1f} \\\\\n" + \
    f"Nodes, final route$^a$ & 207 & {int(imp.final_route_planning_nodes_expanded)} & 250 & {int(pla.final_route_planning_nodes_expanded)} \\\\\n" + \
    f"Nodes incl.\\ greedy eval.$^b$ & -- & {imp.total_nodes_expanded_including_greedy_evaluation:.0f} & -- & {pla.total_nodes_expanded_including_greedy_evaluation:.0f} \\\\\n" + \
    f"Planning time (s) & 1.686 & {imp.planning_time_s_mean:.3f} & 1.470 & {pla.planning_time_s_mean:.4f} \\\\\n" + \
    r"""\bottomrule
\end{tabular}
\\[2pt]\raggedright\scriptsize Publ.\ = published in~\cite{xiang2022}. Mine = measured by my code (planning time: mean of """ + \
    f"{int(imp.repeats)}" + r""" repeats on my hardware, not comparable to the paper's). ``Mine (plain A*)'' is my own baseline, \emph{not} a re-implementation of Ref.~38. Path length and turning angle: waypoint polyline. $^a$Expansions of the final route search only (the quantity compared with Table~6). $^b$Plus every search made while the greedy step evaluated candidate orders (38 extra segment searches; mean of the repeats, range """ + f"{_tot.min()}--{_tot.max()}" + r""" because the greedy step draws its first target subset at random); planning time includes this step.
\end{table}
"""
(OUT / "table_static.tex").write_text(t1)

# ---- Table II: dynamic summary
lines = []
for n in (3, 6, 10):
    for meth, lab in (("improved", "Impr."), ("plain", "Plain")):
        r = S.loc[(n, meth)]
        lines.append(f"{n if meth == 'improved' else ''} & {lab} & {int(r.successes)}/30 & "
                     f"{100 * r.completion_rate:.1f} & {int(r.collisions)} & {int(r.step_limit_failures)} & "
                     f"{r.path_length_mean:.2f}$\\pm${r.path_length_std:.2f} & "
                     f"{r.turning_angle_mean:.0f}$\\pm${r.turning_angle_std:.0f} & "
                     f"{r.replans_per_run_mean:.2f} & {r.replan_time_per_event_ms_mean:.2f} \\\\")
    if n != 10:
        lines.append(r"\midrule")
t2 = r"""\begin{table*}[t]
\caption{Dynamic experiment: 30 paired seeds per obstacle count (180 runs). Length and turning angle: mean$\pm$SD over successful runs only ($n$ = successes); completion over all 30 runs.}
\label{tab:dynamic}
\centering\footnotesize
\begin{tabular}{llrrrrrrrr}
\toprule
Obst. & Method & Success & Compl.\ (\%) & Collisions & 500-step & Path length & Turning (deg) & Replans/run & ms/replan \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table*}
"""
(OUT / "table_dynamic.tex").write_text(t2)

# ---- Table III: paired tests
pl = []
for n in (3, 6, 10):
    p = pt.loc[n]
    pl.append(f"{n} & {int(p.both_success)} & {int(p.improved_only_success)} & {int(p.plain_only_success)} & "
              f"{int(p.both_fail)} & {p.mcnemar_exact_p:.3f} & {p.path_length_mean_diff:.2f} & "
              f"{p.turning_angle_mean_diff:.0f} & {p.steps_mean_diff:.1f} & {p.path_length_wilcoxon_p:.1e} \\\\")
t3 = r"""\begin{table}[t]
\caption{Paired comparison per obstacle count (improved $-$ plain, same seed)}
\label{tab:paired}
\centering\scriptsize
\setlength{\tabcolsep}{2.2pt}
\begin{tabular}{rrrrrrrrrr}
\toprule
Obst. & Both & I only & P only & Neither & McNemar $p$ & $\Delta$len & $\Delta$turn & $\Delta$steps & Wilcoxon $p$ \\
\midrule
""" + "\n".join(pl) + r"""
\bottomrule
\end{tabular}
\\[2pt]\raggedright\scriptsize Both/I only/P only/Neither: which method completed the task. $\Delta$ values: mean paired difference over seeds where both succeeded; Wilcoxon signed-rank $p$ for $\Delta$len (same pairs).
\end{table}
"""
(OUT / "table_paired.tex").write_text(t3)
print(f"wrote {len(macros)} macros and 4 tables to {OUT}")
