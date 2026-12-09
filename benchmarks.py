import numpy as np

from branin_pilot import TRUE_MINIMUM as BRANIN_MINIMUM
from branin_pilot import branin as branin_unit


HARTMANN_WEIGHTS = np.array([1.0, 1.2, 3.0, 3.2])

A3 = np.array([
    [3.0, 10, 30],
    [0.1, 10, 35],
    [3.0, 10, 30],
    [0.1, 10, 35],
])
P3 = 1e-4 * np.array([
    [3689, 1170, 2673],
    [4699, 4387, 7470],
    [1091, 8732, 5547],
    [381, 5743, 8828],
])

A6 = np.array([
    [10, 3, 17, 3.5, 1.7, 8],
    [0.05, 10, 17, 0.1, 8, 14],
    [3, 3.5, 1.7, 10, 17, 8],
    [17, 8, 0.05, 10, 0.1, 14],
])
P6 = 1e-4 * np.array([
    [1312, 1696, 5569, 124, 8283, 5886],
    [2329, 4135, 8307, 3736, 1004, 9991],
    [2348, 1451, 3522, 2883, 3047, 6650],
    [4047, 8828, 8732, 5743, 1091, 381],
])


def branin(points):
    unit_points = (points - np.array([-5.0, 0.0])) / 15.0
    return branin_unit(unit_points)


def hartmann(points, coefficients, centers):
    delta = points[:, None, :] - centers[None, :, :]
    squared_distances = np.sum(coefficients * delta**2, axis=-1)
    return -(np.exp(-squared_distances) @ HARTMANN_WEIGHTS)


def hartmann3(points):
    return hartmann(points, A3, P3)


def hartmann6(points):
    return hartmann(points, A6, P6)


def rastrigin(points):
    return np.sum(points**2 + 10 * (1 - np.cos(2 * np.pi * points)), axis=1)


def ackley(points):
    rms = np.sqrt(np.mean(points**2, axis=1))
    cosine_mean = np.mean(np.cos(2 * np.pi * points), axis=1)
    return -20 * np.expm1(-0.2 * rms) - np.e * np.expm1(cosine_mean - 1)


def validate():
    cases = [
        ("Branin", branin, [np.pi, 2.275], BRANIN_MINIMUM),
        ("Hartmann-3", hartmann3, [0.114614, 0.555649, 0.852547], -3.862779787),
        ("Hartmann-6", hartmann6, [
            0.201690, 0.150011, 0.476874, 0.275332, 0.311652, 0.657300
        ], -3.322368012),
        ("Rastrigin-8", rastrigin, np.zeros(8), 0.0),
        ("Ackley-10", ackley, np.zeros(10), 0.0),
    ]

    for name, objective, minimizer, expected in cases:
        point = np.asarray(minimizer, dtype=float)
        points = np.vstack([point, point + 0.05])
        values = objective(points)
        assert values.shape == (2,)
        assert np.all(np.isfinite(values))
        assert np.isclose(values[0], expected, rtol=0, atol=1e-8)
        assert values[1] > values[0]
        print(f"{name:12s} | near minimum: {values[0]:12.9f} "
              f"| nearby point: {values[1]:12.9f}")

    print("PASS: all five benchmarks match their reference minima and accept batches.")


if __name__ == "__main__":
    validate()
