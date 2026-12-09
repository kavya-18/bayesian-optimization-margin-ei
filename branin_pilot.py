import csv
from time import perf_counter

import numpy as np
from scipy.special import ndtr
from scipy.stats import qmc
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern


METHODS = ("Random search", "PI", "EI", "LCB", "Margin EI")
N_INITIAL = 8
BUDGET = 50
TRUE_MINIMUM = 10 / (8 * np.pi)


def to_branin_domain(points):
    return np.array([-5.0, 0.0]) + 15.0 * points


def branin(points):
    x1, x2 = to_branin_domain(points).T
    b = 5.1 / (4 * np.pi**2)
    c = 5 / np.pi
    t = 1 / (8 * np.pi)
    quadratic = x2 - b * x1**2 + c * x1 - 6
    return quadratic**2 + 10 * (1 - t) * np.cos(x1) + 10


def choose_model_point(method, points, values, candidates, step):
    scale = float(values.std())
    if scale == 0.0:
        scale = 1.0
    standardized = (values - values.mean()) / scale
    gp = GaussianProcessRegressor(
        kernel=Matern(length_scale=0.25, nu=2.5),
        optimizer=None,
        alpha=1e-8,
    )
    gp.fit(points, standardized)
    mean, sd = gp.predict(candidates, return_std=True)
    sd = np.maximum(sd, 1e-12)

    if method == "LCB":
        return candidates[np.argmin(mean - 2.0 * sd)]

    margin = 0.0
    if method == "Margin EI":
        # Step 0 is evaluation 9. Step 41 is evaluation 50.
        margin = 0.50 * (1 - step / (BUDGET - N_INITIAL - 1))

    gap = standardized.min() - margin - mean
    z = gap / sd
    probability = ndtr(z)
    if method == "PI":
        return candidates[np.argmax(probability)]

    density = np.exp(-0.5 * z**2) / np.sqrt(2 * np.pi)
    expected = np.maximum(gap * probability + sd * density, 0.0)
    return candidates[np.argmax(expected)]


def main():
    start = qmc.Sobol(d=2, scramble=True, seed=681).random_base2(m=3)
    start_values = branin(start)
    candidate_pools = [
        qmc.Sobol(d=2, scramble=True, seed=682 + step).random_base2(m=10)
        for step in range(BUDGET - N_INITIAL)
    ]
    random = np.random.default_rng(683)
    rows = []

    print(f"Shared regret at evaluation 8: {start_values.min() - TRUE_MINIMUM:.6f}")
    print("Method         | Cost at 9  | Regret at 50 | Mean seconds per new point")

    for method in METHODS:
        points = start.copy()
        values = start_values.copy()
        seconds = [None] * N_INITIAL

        for step, candidates in enumerate(candidate_pools):
            started = perf_counter()
            if method == "Random search":
                point = random.uniform(size=2)
            else:
                point = choose_model_point(method, points, values, candidates, step)

            points = np.vstack((points, point))
            values = np.append(values, branin(point.reshape(1, 2))[0])
            seconds.append(perf_counter() - started)

        regret = np.minimum.accumulate(values) - TRUE_MINIMUM
        assert len(values) == BUDGET
        assert np.array_equal(points[:N_INITIAL], start)
        assert np.array_equal(values[:N_INITIAL], start_values)
        assert np.all(np.isfinite(values))
        assert np.all((points >= 0.0) & (points <= 1.0))
        assert np.all(regret >= -1e-10)
        assert np.all(np.diff(regret) <= 1e-10)

        for index, (x1, x2) in enumerate(to_branin_domain(points)):
            rows.append([
                method, index + 1, x1, x2, values[index],
                regret[index], seconds[index],
            ])

        mean_seconds = np.mean(seconds[N_INITIAL:])
        print(f"{method:14s} | {values[8]:10.6f} | "
              f"{regret[-1]:12.6f} | {mean_seconds:.6f}", flush=True)

    assert len(rows) == len(METHODS) * BUDGET
    with open("branin_pilot.csv", "w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(["method", "evaluation", "x1", "x2", "cost", "regret", "seconds"])
        writer.writerows(rows)

    print("PASS: 5 methods, 50 evaluations each, shared starts, and nonincreasing regret.")
    print("Saved branin_pilot.csv with 250 data rows.")


if __name__ == "__main__":
    main()
