"""Tables, statistics and figures from results/. Usage: python src/report.py"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import ttest_1samp, ttest_ind

import config as C

ORDER = ["ssm", "drl", "cbf", "proposed"]
SHORT = {"ssm": "ISO SSM", "drl": "PPO без захисту", "cbf": "PPO + CBF-QP", "proposed": "Пропонований"}
TICK = {"ssm": "ISO\nSSM", "drl": "PPO без\nзахисту", "cbf": "PPO +\nCBF-QP", "proposed": "Пропо-\nнований"}
COLOR = {"ssm": "#f47230", "drl": "#00b894", "cbf": "#6a4ce2", "proposed": "#257de0"}
STYLE = {"ssm": (0, (5, 2)), "drl": (0, (1.2, 1.2)), "cbf": (0, (7, 2, 1.5, 2)), "proposed": "-"}
INK, MUTED, GRID = "#191919", "#666666", "#dddddd"

plt.rcParams.update({
    "font.family": "Times New Roman", "mathtext.fontset": "stix", "font.size": 10.5,
    "axes.edgecolor": MUTED, "axes.linewidth": 0.7, "axes.spines.top": False, "axes.spines.right": False,
    "grid.color": GRID, "grid.linewidth": 0.6, "text.color": INK, "axes.labelcolor": INK,
    "xtick.color": INK, "ytick.color": INK, "legend.frameon": False, "savefig.dpi": 300,
})


def per_seed(df):
    """Metrics of every (method, seed) over all test episodes."""
    def agg(g):
        steps = g.steps.sum()
        return pd.Series({
            "success": 100 * g.success.mean(),
            "cycle_time": g.cycle_time.mean(),
            "violation": 1000 * g.violation.sum() / steps,
            "critical": 1000 * g.critical.sum() / steps,
            "contact": 1000 * g.contact.sum() / steps,
            "contact_moving": 1000 * g.contact_moving.sum() / steps,
            "ep_contact": 100 * (g.contact > 0).mean(),
            "ep_contact_moving": 100 * (g.contact_moving > 0).mean(),
            "jerk": np.sqrt(g.jerk_sq.sum() / g.jerk_n.sum()),
            "si_mean": g.si_sum.sum() / steps,
            "si_min": g.si_min.mean(),
            "stop": 100 * g.stopped.sum() / steps,
            "self_collision": 1000 * g.self_collision.sum() / steps,
            "speed_max": g.speed_max.max(),
        })
    return df.groupby(["method", "seed"]).apply(agg, include_groups=False)


def seed_tests(seeds):
    """Compare the proposed method with the others at the level of independent trainings (seeds).

    Against the RL methods: Welch's t-test (5 vs 5); against SSM (deterministic): one-sample t-test.
    """
    rows = []
    prop = seeds.loc["proposed"]
    for other in ("ssm", "drl", "cbf"):
        q = seeds.loc[other]
        for c in ("cycle_time", "violation", "critical", "contact", "jerk"):
            if other == "ssm":
                pv = ttest_1samp(prop[c], q[c].iloc[0]).pvalue
            else:
                pv = ttest_ind(prop[c], q[c], equal_var=False).pvalue
            rows.append(dict(vs=other, metric=c, proposed=prop[c].mean(), other=q[c].mean(), p_value=pv))
    return pd.DataFrame(rows)


def fig_distance(tr):
    fig, axes = plt.subplots(3, 1, figsize=(6.5, 6.6), sharex=True, sharey=True)
    for ax, m, tag in zip(axes, ["ssm", "drl", "proposed"], "абв"):
        s, sp = tr[f"{m}__s_act"], tr[f"{m}__s_p"]
        t = np.arange(1, len(s) + 1) * C.DT
        ax.fill_between(t, s, sp, where=s < sp, color="#ec4647", alpha=0.22, lw=0, label=r"$S_{actual}<S_p$")
        ax.plot(t, s, color=COLOR[m], lw=1.6, label=r"$S_{actual}(t)$")
        ax.plot(t, sp, color=INK, lw=1.1, ls=(0, (4, 2)), label=r"$S_p(t)$")
        ax.axhline(C.D_CRIT, color=MUTED, lw=0.9, ls=":", label=r"$d_{crit}$")
        if m == "ssm":
            ax.fill_between(t, 0, 1, where=tr["ssm__stopped"].astype(bool), transform=ax.get_xaxis_transform(),
                            color=MUTED, alpha=0.12, lw=0, label="захисна зупинка")
        ax.set_title(f"{tag}) {SHORT[m]}: цикл {len(s) * C.DT:.2f} с", loc="left", fontsize=10.5)
        ax.set_ylabel("Відстань, м")
        ax.grid(True, axis="y")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, fontsize=9.5)
    axes[-1].set_xlabel("Час, с")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(C.FIGURES / "fig5_distance.png")
    plt.close(fig)


def fig_velocity(tr, mean, std):
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(6.5, 5.6), gridspec_kw={"height_ratios": [1.5, 1]})
    for m in ["ssm", "drl", "proposed"]:
        v = tr[f"{m}__speed"]
        ax.plot(np.arange(1, len(v) + 1) * C.DT, v, color=COLOR[m], ls=STYLE[m], lw=1.6, label=SHORT[m])
    ax.set_title("а) швидкість інструмента в тому самому сценарії", loc="left", fontsize=10.5)
    ax.set_xlabel("Час, с")
    ax.set_ylabel("V(t), м/с")
    ax.grid(True, axis="y")
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.27), fontsize=9.5)
    y = np.arange(len(ORDER))
    val = mean.loc[ORDER, "jerk"]
    bx.barh(y, val, xerr=std.loc[ORDER, "jerk"], height=0.6, color=[COLOR[m] for m in ORDER],
            error_kw=dict(lw=0.9, capsize=2.5))
    for i, m in enumerate(ORDER):
        bx.text(val[m] + std.loc[m, "jerk"] + val.max() * 0.015, i, f"{val[m]:.1f}", va="center", fontsize=9.5)
    bx.set_yticks(y, [SHORT[m] for m in ORDER])
    bx.invert_yaxis()
    bx.set_xlim(0, (val + std.loc[ORDER, "jerk"]).max() * 1.13)
    bx.set_xlabel("Jerk RMS, м/с³ (усі тестові епізоди)")
    bx.set_title("б) плавність руху", loc="left", fontsize=10.5)
    bx.grid(True, axis="x")
    fig.tight_layout()
    fig.savefig(C.FIGURES / "fig6_velocity_jerk.png")
    plt.close(fig)


def fig_metrics(mean, std):
    fig, axes = plt.subplots(2, 2, figsize=(6.5, 5.4))
    x = np.arange(len(ORDER))
    panels = [("cycle_time", "а) час циклу, с"), ("violation", "б) порушення SSM на 1000 кроків"),
              ("critical", "в) кроки з d < 0,05 м на 1000"), (None, "г) кроки з контактом на 1000")]
    for ax, (key, title) in zip(axes.ravel(), panels):
        if key:
            val, err = mean.loc[ORDER, key], std.loc[ORDER, key]
            ax.bar(x, val, yerr=err, width=0.6, color=[COLOR[m] for m in ORDER], error_kw=dict(lw=0.9, capsize=2.5))
        else:
            moving = mean.loc[ORDER, "contact_moving"]
            val, err = mean.loc[ORDER, "contact"], std.loc[ORDER, "contact"]
            ax.bar(x, moving, width=0.6, color="#4a4a4a", label="робот рухається")
            ax.bar(x, val - moving, bottom=moving, width=0.6, color="#c9c9c9", hatch="///", edgecolor="#8a8a8a",
                   linewidth=0, label="робот стоїть")
            ax.errorbar(x, val, yerr=err, fmt="none", ecolor=INK, lw=0.9, capsize=2.5)
            ax.legend(fontsize=8.5)
        top = max((val + err).max(), 1e-3)
        for i, m in enumerate(ORDER):
            ax.text(i, val[m] + err[m] + top * 0.02, f"{val[m]:.2f}" if val[m] < 10 else f"{val[m]:.1f}",
                    ha="center", va="bottom", fontsize=9)
        ax.set_ylim(0, top * 1.18)
        ax.set_title(title, loc="left", fontsize=10.5)
        ax.set_xticks(x, [TICK[m] for m in ORDER], fontsize=8.5)
        ax.grid(True, axis="y")
        ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(C.FIGURES / "fig7_metrics.png")
    plt.close(fig)


def fig_learning():
    """Extra figure: learning curves (share of successful episodes)."""
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    grid = np.linspace(5e4, C.TOTAL_STEPS, 200)
    for m in ("drl", "cbf", "proposed"):
        curves = []
        for s in C.TRAIN_SEEDS:
            d = pd.read_csv(C.RESULTS / "train" / f"{m}_s{s}.monitor.csv", skiprows=1).sort_values("t")
            r = d.is_success.astype(str).map({"True": 1.0, "False": 0.0, "1": 1.0, "0": 0.0}).rolling(200, min_periods=20).mean()
            curves.append(np.interp(grid, d.l.cumsum(), r.bfill()))
        c = np.array(curves)
        ax.plot(grid / 1e6, 100 * c.mean(0), color=COLOR[m], ls=STYLE[m], lw=1.6, label=SHORT[m])
        ax.fill_between(grid / 1e6, 100 * c.min(0), 100 * c.max(0), color=COLOR[m], alpha=0.12, lw=0)
    ax.set_xlabel("Кроки навчання, млн")
    ax.set_ylabel("Успішні епізоди, %")
    ax.set_ylim(0, 104)
    ax.grid(True, axis="y")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(C.FIGURES / "fig_extra_learning.png")
    plt.close(fig)


def main():
    C.FIGURES.mkdir(exist_ok=True)
    df = pd.read_csv(C.RESULTS / "episodes.csv")
    seeds = per_seed(df)
    mean = seeds.groupby("method").mean().loc[ORDER]
    std = seeds.groupby("method").std().loc[ORDER].fillna(0.0)
    seeds.to_csv(C.RESULTS / "metrics_per_seed.csv")
    pd.concat({"mean": mean, "std_over_seeds": std}, axis=1).T.to_csv(C.RESULTS / "table1_summary.csv")
    tests = seed_tests(seeds)
    tests.to_csv(C.RESULTS / "stat_tests.csv", index=False)

    tr = np.load(C.RESULTS / "trace.npz")
    fig_distance(tr)
    fig_velocity(tr, mean, std)
    fig_metrics(mean, std)
    fig_learning()

    print(mean.T.round(3).to_string())
    print("\nСКВ між seed:\n", std.T.round(3).to_string())
    print("\n", tests.to_string(index=False))
    for name in ("eval_meta.json", "latency.json"):
        path = C.RESULTS / name
        if path.exists():
            print(json.dumps(json.loads(path.read_text(encoding="utf-8")), indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
