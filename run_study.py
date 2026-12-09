import argparse
import csv
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.special import ndtr
from scipy.stats import qmc
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern
from threadpoolctl import threadpool_limits

import benchmarks as objectives


# objective, dimension, total budget, lower bound, upper bound, reference minimum
PROBLEMS = {
    "branin": (objectives.branin, 2, 50, [-5, 0], [10, 15],
               objectives.BRANIN_MINIMUM),
    "hartmann3": (objectives.hartmann3, 3, 75, 0, 1, -3.862779787),
    "hartmann6": (objectives.hartmann6, 6, 150, 0, 1, -3.322368012),
    "rastrigin": (objectives.rastrigin, 8, 160, -5.12, 5.12, 0.0),
    "ackley": (objectives.ackley, 10, 200, -32.768, 32.768, 0.0),
}
METHODS = ("Random search", "PI", "EI", "LCB", "Margin EI")


def sobol_points(dimension, seed, power):
    return qmc.Sobol(d=dimension, scramble=True, seed=seed).random_base2(power)


def choose_point(method, points, values, step, steps, seed, length_scale, start_margin):
    scale = float(values.std()) or 1.0
    standardized = (values - values.mean()) / scale
    refit = step % 10 == 0
    gp = GaussianProcessRegressor(
        kernel=Matern(length_scale=length_scale,
                      length_scale_bounds=(0.05, 2.0), nu=2.5),
        optimizer="fmin_l_bfgs_b" if refit else None,
        alpha=1e-8,
    )
    gp.fit(points, standardized)
    dimension = points.shape[1]
    incumbent = points[np.argmin(values)]

    global_points = sobol_points(dimension, seed, power=10)
    local_unit = sobol_points(dimension, seed + 1, power=8)
    local_radius = 0.10
    local_low = np.maximum(0.0, incumbent - local_radius)
    local_high = np.minimum(1.0, incumbent + local_radius)
    local_points = local_low + (local_high - local_low) * local_unit
    candidates = np.vstack((global_points, local_points))

    mean, sd = gp.predict(candidates, return_std=True)
    sd = np.maximum(sd, 1e-12)
    if method == "LCB":
        score = 2.0 * sd - mean
    else:
        margin = 0.0
        if method == "Margin EI":
            margin = start_margin * (1 - step / (steps - 1))
        gap = standardized.min() - margin - mean
        z = gap / sd
        probability = ndtr(z)
        if method == "PI":
            score = probability
        else:
            density = np.exp(-0.5 * z**2) / np.sqrt(2 * np.pi)
            score = np.maximum(gap * probability + sd * density, 0.0)

    return candidates[np.argmax(score)], float(gp.kernel_.length_scale)


def run(problem_name, seed, output_path, methods, start_margin):
    objective, dimension, budget, lower, upper, minimum = PROBLEMS[problem_name]
    lower = np.asarray(lower)
    width = np.asarray(upper) - lower
    initial_count = 2 * dimension + 4
    steps = budget - initial_count

    # Generate a full power-of-two Sobol batch, then take the required prefix.
    start = sobol_points(dimension, seed, (initial_count - 1).bit_length())
    start = start[:initial_count]
    start_values = objective(lower + width * start)
    random = np.random.default_rng(np.random.SeedSequence([seed, 1]))

    rows = []
    print(f"{problem_name}: {initial_count} shared starting points, "
          f"{steps} sequential evaluations per method.")
    print(f"Shared initial regret: {start_values.min() - minimum:.6f}")
    print("Method         | Final regret | Mean seconds/step | Total sequential seconds")

    with threadpool_limits(limits=1):
        for method in methods:
            unit_points = start.copy()
            values = start_values.copy()
            times = [None] * initial_count
            length_scale = 0.25

            for step in range(steps):
                started = perf_counter()
                if method == "Random search":
                    point = random.uniform(size=dimension)
                else:
                    candidate_seed = np.random.SeedSequence(
                        [seed, 2, step]
                    ).generate_state(1)[0]
                    point, length_scale = choose_point(
                        method, unit_points, values, step, steps,
                        int(candidate_seed), length_scale, start_margin
                    )

                value = objective((lower + width * point)[None, :])[0]
                unit_points = np.vstack((unit_points, point))
                values = np.append(values, value)
                times.append(perf_counter() - started)

            regret = np.minimum.accumulate(values) - minimum
            assert values.size == budget
            assert np.array_equal(unit_points[:initial_count], start)
            assert np.array_equal(values[:initial_count], start_values)
            assert np.all(np.isfinite(values))
            assert np.all((unit_points >= 0) & (unit_points <= 1))
            assert np.all(regret >= -1e-8)
            assert np.all(np.diff(regret) <= 1e-10)

            for index, actual in enumerate(lower + width * unit_points):
                rows.append([problem_name, seed, method, index + 1,
                             values[index], regret[index], times[index], *actual])

            measured = times[initial_count:]
            print(f"{method:14s} | {regret[-1]:12.6f} | {np.mean(measured):17.6f} "
                  f"| {sum(measured):24.3f}", flush=True)

    assert len(rows) == len(methods) * budget
    header = ["problem", "seed", "method", "evaluation", "cost", "regret", "seconds"]
    header.extend(f"x{i + 1}" for i in range(dimension))
    with output_path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(header)
        writer.writerows(rows)

    print(f"PASS: shared starts, valid points, full budgets, and nonincreasing regret.")
    print(f"Saved {output_path} with {len(rows)} data rows.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--problem", choices=PROBLEMS, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--margin", type=float, default=0.50)
    parser.add_argument("--margin-only", action="store_true")
    args = parser.parse_args()
    methods = ("Margin EI",) if args.margin_only else METHODS
    run(args.problem, args.seed, args.output, methods, args.margin)
