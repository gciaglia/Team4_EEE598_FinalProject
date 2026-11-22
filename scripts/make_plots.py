"""Build all figures and summary tables from saved per-seed metrics (never hand-entered values).

python scripts/make_plots.py
Reads  results/raw/<task>/<condition>/seed_*/progress.csv (+ metadata.json)
Writes figures/*.png and results/summary/*.{csv,md}
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
RAW, SUMMARY, FIGS = REPO / "results" / "raw", REPO / "results" / "summary", REPO / "figures"
TASK_TITLES = {"reach": "FetchReach (sanity)", "push": "Pushing", "slide": "Sliding",
               "pick_place": "Pick-and-place"}
TASK_ORDER = ["push", "slide", "pick_place", "reach"]
# Slide follow-up with the paper's env settings (10 substeps, 20 cm training reward). Its env-native
# success is also 20 cm, so only the paper-threshold metric is summarised for it.
FOLLOWUP_TASKS = ["slide_paper_env"]
# Paper Fig. 5: the same tasks trained on the shaped reward -|g - s'_object|^2 (success still sparse).
SHAPED_TASKS = {"push": "push_shaped", "slide": "slide_shaped", "pick_place": "pick_place_shaped"}
# Paper Fig. 4: the same tasks with one goal identical in every episode.
SINGLE_GOAL_TASKS = {"push": "push_single_goal", "slide": "slide_single_goal", "pick_place": "pick_place_single_goal"}
# Pick-and-place with the paper's demonstration start state (half the training episodes start grasped).
DEMO_TASKS = {"pick_place": "pick_place_demo", "pick_place_single_goal": "pick_place_single_goal_demo"}
MAIN = {  # condition -> (label, color, linestyle); categorical slots 1-3 of the reference palette
    "ddpg": ("DDPG", "#eb6834", "--"),
    "her_final": ("DDPG+HER (final)", "#2a78d6", "-"),
    "her_future_k4": ("DDPG+HER (future, k=4)", "#1baf7a", "-"),
    "ddpg_count": ("DDPG+count-based", "#8a5cc2", "-."),  # plotted only once its runs exist
}
K_VALUES = [1, 2, 4, 8, 16]
K_RAMP = ["#a9c9f0", "#6fa3e3", "#2a78d6", "#1c58a3", "#123a6e"]  # sequential blue: k is ordered
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb", "savefig.facecolor": "#fcfcfb",
})


def load_runs():
    runs = {}
    for csv in sorted(RAW.glob("*/*/seed_*/progress.csv")):
        task, cond, seed = csv.parts[-4], csv.parts[-3], int(csv.parts[-2].split("_")[1])
        df = pd.read_csv(csv)
        if df.empty:
            continue
        meta_p = csv.parent / "metadata.json"
        meta = json.loads(meta_p.read_text()) if meta_p.exists() else {}
        runs.setdefault(task, {}).setdefault(cond, {})[seed] = (df, meta)
    return runs


def metric_for(task, df):
    """Paper-threshold success where the paper defines one (Fig. 3 semantics), else env-native."""
    return "test/success_rate_paper" if "test/success_rate_paper" in df else "test/success_rate"


def stack(seeds, metric):
    """[n_seeds, n_epochs] truncated to the epochs all seeds have reached."""
    n = min(len(df) for df, _ in seeds.values())
    return np.stack([df[metric].to_numpy()[:n] for df, _ in seeds.values()]), \
        next(iter(seeds.values()))[0]["env_steps"].to_numpy()[:n]


def band(ax, x, Y, color, ls, label):
    m, s = Y.mean(0), Y.std(0)
    ax.fill_between(x, np.clip(m - s, 0, 1), np.clip(m + s, 0, 1), color=color, alpha=0.18, lw=0)
    ax.plot(x, m, color=color, ls=ls, lw=2, label=f"{label} (n={Y.shape[0]})")


def fmt_axes(ax, title, xlabel):
    ax.set_title(title, color=INK, loc="left", fontsize=11)
    ax.set_ylim(-0.02, 1.02)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_xlabel(xlabel)


def fig_r1(runs, metric_kind="paper"):
    tasks = [t for t in TASK_ORDER if t in runs and any(c in runs[t] for c in MAIN)]
    if not tasks:
        return
    fig, axes = plt.subplots(1, len(tasks), figsize=(4.4 * len(tasks), 3.6), squeeze=False)
    for ax, task in zip(axes[0], tasks):
        for cond, (label, color, ls) in MAIN.items():
            if cond not in runs[task]:
                continue
            df0 = next(iter(runs[task][cond].values()))[0]
            metric = metric_for(task, df0) if metric_kind == "paper" else "test/success_rate"
            Y, steps = stack(runs[task][cond], metric)
            band(ax, steps / 1e6, Y, color, ls, label)
        thr = {"push": "7 cm", "slide": "20 cm", "pick_place": "7 cm"}.get(task) if metric_kind == "paper" else None
        fmt_axes(ax, TASK_TITLES[task] + (f"  ·  success < {thr}" if thr else "  ·  env success (5 cm)"),
                 "environment steps (millions)")
    axes[0][0].set_ylabel("test success rate")
    axes[0][0].legend(loc="center right", fontsize=8.5)
    fig.tight_layout()
    name = "R1_ddpg_vs_her.png" if metric_kind == "paper" else "R1b_ddpg_vs_her_env_threshold.png"
    fig.savefig(FIGS / name, dpi=160)
    plt.close(fig)


STRAT_STYLE = {"future": ("#2a78d6", "o"), "episode": ("#1baf7a", "s"), "random": ("#8a5cc2", "^")}
STRAT_JITTER = {"future": 0.93, "episode": 1.0, "random": 1.07}  # multiplicative x offset so lines don't hide


def fig_r2(runs):
    """Fig. 6 analogue: learning curves, then highest / average success vs k for each strategy."""
    for task in TASK_ORDER:
        conds = runs.get(task, {})
        ks = [k for k in K_VALUES if f"her_future_k{k}" in conds]
        if len(ks) < 2:
            continue
        strategies = [st for st in STRAT_STYLE if any(f"her_{st}_k{k}" in conds for k in K_VALUES)]
        fig, axes = plt.subplots(1, 3, figsize=(15, 3.9))
        a1 = axes[0]
        series = [("her_final", "final", "#eb6834", "-")] + \
                 [(f"her_future_k{k}", f"future k={k}", K_RAMP[K_VALUES.index(k)], "-") for k in ks] + \
                 [(f"her_{st}_k4", f"{st} k=4", STRAT_STYLE[st][0], "--") for st in strategies if st != "future"]
        if "ddpg" in conds:
            series.insert(0, ("ddpg", "no HER", MUTED, "--"))
        per_seed = {}
        for cond, label, color, ls in series:
            if cond in conds:
                Y, steps = stack(conds[cond], metric_for(task, next(iter(conds[cond].values()))[0]))
                band(a1, steps / 1e6, Y, color, ls, label)
        for cond in conds:
            if cond.startswith("her_"):
                Y, _ = stack(conds[cond], metric_for(task, next(iter(conds[cond].values()))[0]))
                per_seed[cond] = (Y.max(1), Y.mean(1))
        fmt_axes(a1, f"{TASK_TITLES[task]}: HER goal strategies", "environment steps (millions)")
        a1.set_ylabel("test success rate")
        a1.legend(fontsize=7, ncol=2)
        for stat_i, (ax, name) in enumerate(zip(axes[1:], ["highest", "average"])):
            for st in strategies:
                color, mk = STRAT_STYLE[st]
                xk = [k for k in K_VALUES if f"her_{st}_k{k}" in per_seed]
                v = [per_seed[f"her_{st}_k{k}"][stat_i] for k in xk]
                m = np.array([x.mean() for x in v]); sd = np.array([x.std() for x in v])
                yerr = [m - np.clip(m - sd, 0, 1), np.clip(m + sd, 0, 1) - m]  # band clipped to [0, 1]
                ax.errorbar([k * STRAT_JITTER[st] for k in xk], m, yerr=yerr, color=color, marker=mk,
                            ms=7, lw=2, capsize=3, label=st)
            if "her_final" in per_seed:
                ax.axhline(per_seed["her_final"][stat_i].mean(), color="#eb6834", lw=1.5, ls="--", label="final")
            if "ddpg" in conds:
                Y, _ = stack(conds["ddpg"], metric_for(task, next(iter(conds["ddpg"].values()))[0]))
                ax.axhline((Y.max(1) if stat_i == 0 else Y.mean(1)).mean(), color=MUTED, lw=1.5, ls=":",
                           label="no HER")
            ax.set_xscale("log", base=2)
            ax.set_xticks(K_VALUES, [str(k) for k in K_VALUES])
            fmt_axes(ax, f"{name.capitalize()} test success over training", "k (relabelled goals per original goal)")
            ax.set_ylim(-0.03, 1.05)
        h, l = axes[1].get_legend_handles_labels()
        fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.67, 0), ncol=len(l), fontsize=8, frameon=False)
        fig.tight_layout(rect=(0, 0.07, 1, 1))
        fig.savefig(FIGS / f"R2_strategy_ablation_{task}.png", dpi=160)
        plt.close(fig)


def summarize(runs):
    rows, thr_rows = [], []
    for task in TASK_ORDER + FOLLOWUP_TASKS + list(SHAPED_TASKS.values()) + list(SINGLE_GOAL_TASKS.values()) + list(DEMO_TASKS.values()):
        for cond, seeds in sorted(runs.get(task, {}).items()):
            df0 = next(iter(seeds.values()))[0]
            metrics = [metric_for(task, df0)] if task in FOLLOWUP_TASKS else [metric_for(task, df0), "test/success_rate"]
            for metric in dict.fromkeys(metrics):
                Y, steps = stack(seeds, metric)
                finals, bests = Y[:, -1], Y.max(1)
                auc = Y.mean(1)  # normalised area under the success curve (0..1)
                metas = [m for _, m in seeds.values()]
                rt = [m.get("total_wall_time_s") for m in metas if m.get("total_wall_time_s")]
                last = [df["wall_time_s"].iloc[-1] for df, _ in seeds.values()]
                rows.append({
                    "task": task, "condition": cond,
                    "metric": "paper_threshold" if metric.endswith("_paper") else "env_native",
                    "seeds": " ".join(map(str, sorted(seeds))), "n_seeds": len(seeds),
                    "epochs": Y.shape[1], "env_steps": int(steps[-1]),
                    "final_mean": finals.mean(), "final_std": finals.std(),
                    "best_mean_curve": Y.mean(0).max(), "best_per_seed_mean": bests.mean(),
                    "auc_mean": auc.mean(), "auc_std": auc.std(),
                    "runtime_h_mean": (np.mean(rt) if rt else np.mean(last)) / 3600,
                    "finished_seeds": sum(bool(m.get("finished")) for m in metas),
                })
                if metric == metric_for(task, df0):
                    for seed, (df, meta) in seeds.items():
                        y = df[metric].to_numpy()
                        r = {"task": task, "condition": cond, "seed": seed}
                        for level in (0.5, 0.8, 0.9):
                            hit = np.nonzero(y >= level)[0]
                            r[f"steps_to_{int(level*100)}"] = int(df["env_steps"].iloc[hit[0]]) if len(hit) else None
                            r[f"hours_to_{int(level*100)}"] = round(df["wall_time_s"].iloc[hit[0]] / 3600, 3) if len(hit) else None
                        thr_rows.append(r)
    summary = pd.DataFrame(rows)
    thresholds = pd.DataFrame(thr_rows)
    SUMMARY.mkdir(parents=True, exist_ok=True)
    summary.to_csv(SUMMARY / "summary.csv", index=False)
    thresholds.to_csv(SUMMARY / "time_to_threshold.csv", index=False)
    return summary, thresholds


def fig_r3(thresholds):
    if thresholds.empty:
        return
    tasks = [t for t in TASK_ORDER if t in set(thresholds.task) and t != "reach"]
    if not tasks:
        return
    fig, axes = plt.subplots(2, len(tasks), figsize=(4.4 * len(tasks), 6), squeeze=False)
    levels = [50, 80, 90]
    for j, task in enumerate(tasks):
        d = thresholds[thresholds.task == task]
        conds = [c for c in MAIN if c in set(d.condition)]
        for i, (col, unit, scale) in enumerate([("steps_to", "env steps (millions)", 1e6), ("hours_to", "wall-clock hours", 1)]):
            ax = axes[i][j]
            width = 0.8 / max(len(conds), 1)
            for ci, cond in enumerate(conds):
                dc = d[d.condition == cond]
                label, color, _ = MAIN[cond]
                means, errs, reached = [], [], []
                for lv in levels:
                    v = pd.to_numeric(dc[f"{col}_{lv}"], errors="coerce").dropna() / scale
                    means.append(v.mean() if len(v) else 0)
                    errs.append(v.std() if len(v) > 1 else 0)
                    reached.append(f"{len(v)}/{len(dc)}")
                x = np.arange(len(levels)) + (ci - (len(conds) - 1) / 2) * width
                ax.bar(x, means, width * 0.92, yerr=errs, color=color, label=label, capsize=2,
                       error_kw={"elinewidth": 1, "ecolor": INK})
                for xi, m, e, rc in zip(x, means, errs, reached):
                    ax.annotate(rc, (xi, m + e), xytext=(0, 3), textcoords="offset points",
                                ha="center", va="bottom", fontsize=7, color=MUTED)
            ax.set_axisbelow(True)
            ax.margins(y=0.12)
            ax.set_xticks(range(len(levels)), [f"{lv}%" for lv in levels])
            ax.set_ylabel(unit)
            if i == 0:
                ax.set_title(f"{TASK_TITLES[task]}: time to success level\n(labels: seeds reaching level; hours at 22 parallel runs)",
                             loc="left", fontsize=10, color=INK)
    axes[0][0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGS / "R3_time_to_threshold.png", dpi=160)
    plt.close(fig)


def fig_r4_slide_followup(runs):
    """Slide under the Gymnasium-Robotics defaults vs the paper's env settings (both scored at 20 cm)."""
    panels = [("slide", "Slide · env defaults\n20 substeps, 5 cm training reward"),
              ("slide_paper_env", "Slide · paper settings\n10 substeps, 20 cm training reward")]
    panels = [(t, title) for t, title in panels if t in runs]
    if len(panels) < 2:
        return
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.9), sharey=True)
    for ax, (task, title) in zip(axes, panels):
        for cond, (label, color, ls) in MAIN.items():
            if cond in runs[task]:
                Y, steps = stack(runs[task][cond], "test/success_rate_paper")
                band(ax, steps / 1e6, Y, color, ls, label)
        fmt_axes(ax, title, "environment steps (millions)")
    axes[0].set_ylabel("test success rate (< 20 cm)")
    axes[1].legend(loc="lower right", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(FIGS / "R4_slide_followup.png", dpi=160)
    plt.close(fig)


def merged_legend(axes):
    """Legend entries from several panels, each label once (panels may show different series)."""
    seen = {}
    for ax in axes:
        for h, l in zip(*ax.get_legend_handles_labels()):
            seen.setdefault(l.split(" (n=")[0], (h, l))
    return [v[0] for v in seen.values()], [v[1] for v in seen.values()]


def fig_variant_vs_main(runs, variant, tags, filename, conds=("ddpg", "her_final")):
    """DDPG and DDPG+HER(final) on the main multi-goal sparse runs (solid) vs a variant (dotted)."""
    tasks = [t for t in ["push", "slide", "pick_place"] if t in runs and variant[t] in runs]
    if not tasks:
        return
    fig, axes = plt.subplots(1, len(tasks), figsize=(4.4 * len(tasks), 3.7), squeeze=False)
    for ax, task in zip(axes[0], tasks):
        for cond in conds:
            label, color, _ = MAIN[cond]
            for src, ls, tag in ((task, "-", tags[0]), (variant[task], ":", tags[1])):
                if cond in runs.get(src, {}):
                    Y, steps = stack(runs[src][cond], "test/success_rate_paper")
                    band(ax, steps / 1e6, Y, color, ls, f"{label}, {tag}")
        thr = {"push": "7 cm", "slide": "20 cm", "pick_place": "7 cm"}[task]
        fmt_axes(ax, f"{TASK_TITLES[task]}  ·  success < {thr}", "environment steps (millions)")
    axes[0][0].set_ylabel("test success rate")
    if len(conds) <= 2:
        axes[0][-1].legend(loc="upper left", fontsize=8)
        fig.tight_layout()
    else:  # many series: one shared legend below the panels
        h, l = merged_legend(axes[0])
        fig.legend(h, l, loc="lower center", ncol=(len(l) + 1) // 2, fontsize=8, frameon=False)
        fig.tight_layout(rect=(0, 0.12, 1, 1))
    fig.savefig(FIGS / filename, dpi=160)
    plt.close(fig)


def fig_r5_shaped(runs):
    """Paper Fig. 5: sparse vs shaped training reward."""
    fig_variant_vs_main(runs, SHAPED_TASKS, ("sparse", "shaped"), "R5_shaped_reward.png")


def fig_r6_single_goal(runs):
    """Paper Fig. 4: multi-goal (Fig. 3 runs) vs one fixed goal."""
    fig_variant_vs_main(runs, SINGLE_GOAL_TASKS, ("multi-goal", "single goal"), "R6_single_goal.png",
                        conds=("ddpg", "her_final", "ddpg_count"))


def fig_r7_demo(runs):
    """Pick-and-place without (solid) vs with (dotted) the demonstration start state."""
    panels = [(base, demo, title) for (base, demo), title in zip(
        DEMO_TASKS.items(), ["Pick-and-place, multi-goal", "Pick-and-place, single goal (in the air)"])
        if base in runs and demo in runs]
    if not panels:
        return
    fig, axes = plt.subplots(1, len(panels), figsize=(5.2 * len(panels), 3.8), squeeze=False, sharey=True)
    for ax, (base, demo, title) in zip(axes[0], panels):
        for cond in ("ddpg", "her_final", "ddpg_count"):
            label, color, _ = MAIN[cond]
            for src, ls, tag in ((base, "-", "no demo state"), (demo, ":", "demo state")):
                if cond in runs.get(src, {}):
                    Y, steps = stack(runs[src][cond], "test/success_rate_paper")
                    band(ax, steps / 1e6, Y, color, ls, f"{label}, {tag}")
        fmt_axes(ax, f"{title}  ·  success < 7 cm", "environment steps (millions)")
    axes[0][0].set_ylabel("test success rate")
    h, l = merged_legend(axes[0])
    fig.legend(h, l, loc="lower center", ncol=(len(l) + 1) // 2, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    fig.savefig(FIGS / "R7_pick_place_demo.png", dpi=160)
    plt.close(fig)


def write_markdown(summary):
    if summary.empty:
        return
    s = summary.copy()
    s["final (mean ± std)"] = s.apply(lambda r: f"{r.final_mean:.2f} ± {r.final_std:.2f}", axis=1)
    s["AUC (mean ± std)"] = s.apply(lambda r: f"{r.auc_mean:.2f} ± {r.auc_std:.2f}", axis=1)
    s["best mean curve"] = s.best_mean_curve.map("{:.2f}".format)
    s["runtime h"] = s.runtime_h_mean.map("{:.2f}".format)
    cols = ["task", "condition", "metric", "seeds", "epochs", "final (mean ± std)", "best mean curve",
            "AUC (mean ± std)", "runtime h", "finished_seeds"]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(r[c]) for c in cols) + " |" for _, r in s.iterrows()]
    (SUMMARY / "summary.md").write_text(
        "# Table R1 - success summary (auto-generated by scripts/make_plots.py)\n\n"
        "final = success at the last logged epoch; AUC = mean success over all logged epochs.\n"
        "paper_threshold = 7 cm (Push, Pick-and-place) / 20 cm (Slide); env_native = 5 cm.\n\n"
        + "\n".join(lines) + "\n")


def fig_bitflip():
    """Paper Fig. 1 analogue: final success vs number of bits, DQN vs DQN+HER, plus HER learning curves."""
    rows, curves = [], {}
    for csv in sorted((RAW / "bitflip").glob("n*/*/seed_*/progress.csv")):
        n, cond, seed = int(csv.parts[-4][1:]), csv.parts[-3], int(csv.parts[-2][5:])
        df = pd.read_csv(csv)
        if df.empty:
            continue
        meta_p = csv.parent / "metadata.json"
        finished = meta_p.exists() and json.loads(meta_p.read_text()).get("finished", False)
        y = df["test/success_rate"].to_numpy()
        hit = np.nonzero(y >= 0.9)[0]
        rows.append({"n_bits": n, "condition": cond, "seed": seed, "epochs": len(df), "finished": finished,
                     "final_success": y[-1], "best_success": y.max(),
                     "epochs_to_90": int(df["epoch"].iloc[hit[0]]) + 1 if len(hit) else None})
        curves.setdefault((n, cond), []).append(y)
    if not rows:
        return
    d = pd.DataFrame(rows)
    SUMMARY.mkdir(parents=True, exist_ok=True)
    d.to_csv(SUMMARY / "bitflip_runs.csv", index=False)
    agg = d.groupby(["n_bits", "condition"]).agg(
        seeds=("seed", "count"), finished=("finished", "sum"), final_mean=("final_success", "mean"),
        final_std=("final_success", "std"), best_mean=("best_success", "mean"),
        seeds_reaching_90=("epochs_to_90", "count"), median_epochs_to_90=("epochs_to_90", "median")).reset_index()
    agg.to_csv(SUMMARY / "bitflip_summary.csv", index=False)

    styles = {"dqn": ("DQN", "#eb6834", "--", "s"), "dqn_her_final": ("DQN+HER (final)", "#2a78d6", "-", "o")}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.8))
    for cond, (label, color, ls, mk) in styles.items():
        g = agg[agg.condition == cond].sort_values("n_bits")
        if g.empty:
            continue
        a1.errorbar(g.n_bits, g.final_mean, yerr=g.final_std.fillna(0), color=color, ls=ls, marker=mk, ms=6,
                    lw=2, capsize=3, label=f"{label} (n={int(g.seeds.min())} seeds)")
    fmt_axes(a1, "Bit-flipping: final test success (paper Fig. 1)", "number of bits n")
    a1.set_ylabel("success rate")
    a1.legend(fontsize=8.5, loc="center left")
    ns = sorted(n for n, c in curves if c == "dqn_her_final")
    ramp = matplotlib.colormaps["Blues"](np.linspace(0.35, 1.0, max(len(ns), 1)))
    for color, n in zip(ramp, ns):
        Y = np.stack([y[:min(map(len, curves[(n, "dqn_her_final")]))] for y in curves[(n, "dqn_her_final")]])
        a2.plot(np.arange(1, Y.shape[1] + 1), Y.mean(0), color=color, lw=1.8, label=f"n={n}")
    fmt_axes(a2, "DQN+HER learning curves (mean over seeds)", "epoch (800 episodes each)")
    a2.legend(fontsize=7.5, ncol=2, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIGS / "R0_bitflip.png", dpi=160)
    plt.close(fig)
    print(agg.round(3).to_string(index=False))


def main():
    FIGS.mkdir(exist_ok=True)
    fig_bitflip()
    runs = load_runs()
    if not runs:
        sys.exit("no runs found under results/raw")
    fig_r1(runs, "paper")
    fig_r1(runs, "env")
    fig_r2(runs)
    fig_r4_slide_followup(runs)
    fig_r5_shaped(runs)
    fig_r6_single_goal(runs)
    fig_r7_demo(runs)
    summary, thresholds = summarize(runs)
    fig_r3(thresholds)
    write_markdown(summary)
    print(f"wrote figures to {FIGS} and tables to {SUMMARY}")
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(summary[["task", "condition", "metric", "n_seeds", "epochs", "final_mean", "final_std",
                       "best_mean_curve", "auc_mean"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
