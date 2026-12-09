import argparse
from pathlib import Path
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import rankdata

PROBLEMS = {
    "branin": ("Branin", 50, 8, [-5, 0], [10, 15], 10 / (8 * np.pi)),
    "hartmann3": ("Hartmann-3", 75, 10, [0]*3, [1]*3, -3.862779787),
    "hartmann6": ("Hartmann-6", 150, 16, [0]*6, [1]*6, -3.322368012),
    "rastrigin": ("Rastrigin-8", 160, 20, [-5.12]*8, [5.12]*8, 0),
    "ackley": ("Ackley-10", 200, 24, [-32.768]*10, [32.768]*10, 0),
}
METHODS = ["Random search", "PI", "EI", "LCB", "Margin EI"]
COLORS = ["#59636c", "#0072b2", "#009e73", "#d55e00", "#a04c92"]
SEEDS = range(68101, 68121)
DIAGNOSTIC = ["branin", "hartmann6"]
FLOOR = 1e-12


def audit_run(frame, problem, seed, method):
    _, budget, initial, low, high, optimum = PROBLEMS[problem]
    coordinates = [f"x{i+1}" for i in range(len(low))]
    assert np.array_equal(frame.evaluation, np.arange(1, budget+1))
    assert frame.problem.eq(problem).all() and frame.seed.eq(seed).all()
    assert frame.method.eq(method).all()
    points = frame[coordinates].to_numpy()
    assert np.isfinite(points).all()
    assert np.all(points >= np.asarray(low)-1e-10)
    assert np.all(points <= np.asarray(high)+1e-10)
    assert np.isfinite(frame.cost).all() and np.isfinite(frame.regret).all()
    assert (frame.regret >= -1e-8).all()
    np.testing.assert_allclose(frame.regret, np.minimum.accumulate(frame.cost)-optimum,
                               rtol=0, atol=1e-10)
    assert frame.seconds.iloc[:initial].isna().all()
    times = frame.seconds.iloc[initial:]
    assert np.isfinite(times).all() and (times >= 0).all()
    return frame.iloc[:initial][coordinates + ["cost"]].to_numpy()


def read_results(path):
    main, sensitivity = {}, {}
    with ZipFile(path) as archive:
        names = {name.replace(chr(92), "/"): name for name in archive.namelist()
                 if name.lower().endswith(".csv")}
        expected = set()
        for problem in PROBLEMS:
            for seed in SEEDS:
                name = f"results_main/{problem}_{seed}.csv"
                expected.add(name)
                with archive.open(names[name]) as file:
                    frame = pd.read_csv(file)
                assert set(frame.method) == set(METHODS)
                main[problem, seed] = {}
                for method in METHODS:
                    run = frame.loc[frame.method.eq(method)]
                    start = audit_run(run, problem, seed, method)
                    if method == METHODS[0]:
                        reference_start = start
                    np.testing.assert_array_equal(start, reference_start)
                    main[problem, seed][method] = run

                if problem in DIAGNOSTIC:
                    for margin in [0.25, 1.0]:
                        name = f"results_sensitivity/{problem}_{seed}_margin{margin:.2f}.csv"
                        expected.add(name)
                        with archive.open(names[name]) as file:
                            run = pd.read_csv(file)
                        start = audit_run(run, problem, seed, "Margin EI")
                        np.testing.assert_array_equal(start, reference_start)
                        sensitivity[problem, seed, margin] = run
        assert set(names) == expected
    return main, sensitivity


def summary(runs):
    final = np.array([run.regret.iloc[-1] for run in runs])
    hit = [int(run.loc[run.regret.le(1), "evaluation"].iloc[0])
           for run in runs if run.regret.le(1).any()]
    return dict(mean=final.mean(), se=final.std(ddof=1)/np.sqrt(len(final)),
                median=np.median(final), hits=len(hit),
                median_evaluations_to_hit=np.median(hit) if hit else np.nan,
                mean_seconds_per_step=np.mean([run.seconds.mean() for run in runs]))


def signed_rank(difference):
    difference = np.round(difference, 12)
    difference = difference[difference != 0]
    ranks = np.rint(2*rankdata(np.abs(difference))).astype(int)
    counts = np.array([1], dtype=np.int64)
    for rank in ranks:
        next_counts = np.zeros(len(counts)+rank, dtype=np.int64)
        next_counts[:len(counts)] += counts
        next_counts[rank:] += counts
        counts = next_counts
    positive = ranks[difference > 0].sum()
    statistic = min(positive, ranks.sum()-positive)
    return statistic/2, min(1.0, 2*counts[:statistic+1].sum()/counts.sum())


def save(fig, output, name):
    for suffix in ("pdf", "png"):
        fig.savefig(output / f"{name}.{suffix}", bbox_inches="tight", dpi=190)
    plt.close(fig)


def make_plots(output, main, sensitivity, finalists, comparisons):
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False})
    for kind in ("convergence", "final_regret"):
        fig, axes = plt.subplots(2, 3, figsize=(12, 6.4), layout="constrained")
        for ax, (problem, (label, budget, initial, *_)) in zip(axes.flat, PROBLEMS.items()):
            ax.set_title(label, loc="left", fontweight="bold")
            if kind == "convergence":
                for method, color in zip(METHODS, COLORS):
                    values = np.array([main[problem, s][method].regret for s in SEEDS])
                    logs = np.log10(np.maximum(values, FLOOR))
                    mean = logs.mean(axis=0)
                    se = logs.std(axis=0, ddof=1)/np.sqrt(len(SEEDS))
                    x = np.arange(1, budget+1)
                    ax.plot(x, mean, color=color, label=method)
                    ax.fill_between(x, mean-se, mean+se, color=color, alpha=.14)
                ax.axhline(0, ls=":", color="0.55", lw=1)
                ax.axvline(initial, ls="--", color="0.55", lw=1)
                ax.set(xlabel="Evaluations", ylabel="Mean log₁₀ simple regret")
            else:
                values = [np.log10(np.maximum(finalists[problem, m], FLOOR)) for m in METHODS]
                bp = ax.boxplot(values, patch_artist=True, showfliers=False,
                                medianprops={"color":"#222222"})
                for i, (box, color, y) in enumerate(zip(bp["boxes"], COLORS, values), 1):
                    box.set_facecolor(color)
                    box.set_alpha(.23)
                    ax.scatter(i+np.linspace(-.11, .11, len(y)), y, s=10, color=color, alpha=.7)
                ax.set_xticks(range(1, 6), ["Random", "PI", "EI", "LCB", "Margin EI"],
                              rotation=22)
                ax.set_ylabel("Log₁₀ final regret")
            ax.grid(axis="y", alpha=.2)
        axes.flat[-1].axis("off")
        if kind == "convergence":
            handles, labels = axes.flat[0].get_legend_handles_labels()
            axes.flat[-1].legend(handles, labels, loc="center", frameon=False,
                                title="Bands show ±1 standard error")
        save(fig, output, kind)

    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.6), layout="constrained")
    for ax, problem in zip(axes, DIAGNOSTIC):
        for seed in SEEDS:
            values = [finalists[problem, "EI"][seed-68101],
                      sensitivity[problem, seed, .25].regret.iloc[-1],
                      finalists[problem, "Margin EI"][seed-68101],
                      sensitivity[problem, seed, 1.0].regret.iloc[-1]]
            ax.plot([0, .25, .5, 1], np.log10(np.maximum(values, FLOOR)),
                    color=COLORS[-1], alpha=.35, marker="o", ms=3)
        ax.set(title=PROBLEMS[problem][0], xlabel="Starting improvement margin",
               ylabel="Log₁₀ final regret", xticks=[0, .25, .5, 1])
    save(fig, output, "ablation_and_sensitivity")

    baseline = comparisons.query("problem == 'branin' and selected_baseline").baseline.iloc[0]
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.1), layout="constrained", sharey=True)
    x1, x2 = np.meshgrid(np.linspace(-5, 10, 200), np.linspace(0, 15, 200))
    branin = (x2-5.1*x1**2/(4*np.pi**2)+5*x1/np.pi-6)**2 + 10*(1-1/(8*np.pi))*np.cos(x1)+10
    for ax, method in zip(axes, [baseline, "Margin EI"]):
        ax.contour(x1, x2, branin, levels=[1, 3, 10, 25, 60, 120, 200],
                   colors="#b8c0c7", linewidths=.75)
        run = main["branin", 68101][method]
        ax.scatter(run.x1.iloc[:8], run.x2.iloc[:8], c="black", marker="x", label="Shared start")
        later = run.iloc[8:]
        dots = ax.scatter(later.x1, later.x2, c=later.evaluation, cmap="viridis",
                          vmin=9, vmax=50, s=27)
        ax.scatter([-np.pi, np.pi, 3*np.pi], [12.275, 2.275, 2.475], marker="*",
                   s=75, facecolors="none", edgecolors="#ad4019", label="Global minimizer")
        ax.set(title=method, xlabel="x₁", xlim=(-5, 10), ylim=(0, 15))
    axes[0].set_ylabel("x₂")
    axes[0].legend(loc="upper left", frameon=True, fontsize=8)
    fig.colorbar(dots, ax=axes, label="Evaluation")
    save(fig, output, "branin_sampling_seed_68101")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    data, sensitivity = read_results(args.archive)
    finalists = {}
    summary_rows, tests, settings = [], [], []
    for problem in PROBLEMS:
        for method in METHODS:
            runs = [data[problem, seed][method] for seed in SEEDS]
            finalists[problem, method] = np.array([run.regret.iloc[-1] for run in runs])
            summary_rows.append(dict(problem=problem, method=method, **summary(runs)))
        baseline = min(METHODS[:-1], key=lambda m: np.median(finalists[problem, m]))
        for method in METHODS[:-1]:
            diff = finalists[problem, "Margin EI"] - finalists[problem, method]
            statistic, p = signed_rank(diff)
            tests.append(dict(problem=problem, baseline=method, selected_baseline=method==baseline,
                              median_paired_difference=np.median(diff), wins=int((diff < 0).sum()),
                              ties=int((diff == 0).sum()), losses=int((diff > 0).sum()),
                              statistic=statistic, p_raw=p))
        if problem in DIAGNOSTIC:
            for margin in (0, .25, .5, 1):
                if margin in (0, .5):
                    method = "EI" if margin == 0 else "Margin EI"
                    runs = [data[problem, seed][method] for seed in SEEDS]
                else:
                    runs = [sensitivity[problem, seed, margin] for seed in SEEDS]
                settings.append(dict(problem=problem, starting_margin=margin, **summary(runs)))

    tests = pd.DataFrame(tests)
    ordered = tests.p_raw.sort_values()
    tests["p_holm_20"] = np.minimum(1, np.maximum.accumulate(
        ordered.to_numpy()*np.arange(len(ordered), 0, -1)
    ))[ordered.index.argsort()]
    pd.DataFrame(summary_rows).to_csv(args.output/"main_metrics.csv", index=False)
    tests.to_csv(args.output/"paired_tests.csv", index=False)
    pd.DataFrame(settings).to_csv(args.output/"margin_sensitivity.csv", index=False)
    make_plots(args.output, data, sensitivity, finalists, tests)
    main_rows = sum(len(run) for methods in data.values() for run in methods.values())
    sensitivity_rows = sum(len(run) for run in sensitivity.values())
    audit = (f"PASS: {len(data)} main CSVs and {len(sensitivity)} sensitivity CSVs.\n"
             f"PASS: {main_rows:,} main and {sensitivity_rows:,} sensitivity evaluation rows.\n"
             "Verified method sets, budgets, seeds, bounds, shared starts, timings, and regret.\n")
    (args.output/"audit.txt").write_text(audit, encoding="utf-8")
    print(audit)
    print(tests.loc[tests.selected_baseline].to_string(index=False))


if __name__ == "__main__":
    main()
