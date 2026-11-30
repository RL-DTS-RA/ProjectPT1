import numpy as np

from scheduler.data.traces import BIN_S, load_series


def test_partial_bins_are_time_weighted():
    df = load_series(np.array([150.0]), np.array([750.0]), np.array([2.0]), np.array([1.0]), 900)
    assert np.allclose(df.cpu_demand, [1, 2, 1])
    assert np.allclose(df.running, [0.5, 1, 0.5])
    assert list(df.arrivals) == [1, 0, 0]


def test_total_work_is_conserved():
    rng = np.random.default_rng(0)
    a = rng.uniform(0, 10_000, 500)
    e = a + rng.exponential(800, 500)
    v = rng.uniform(0.1, 4, 500)
    horizon = float(e.max()) + 1
    df = load_series(a, e, v, v, horizon)
    assert np.isclose((df.cpu_demand * BIN_S).sum(), (v * (e - a)).sum())


def test_clipped_to_horizon():
    df = load_series(np.array([-100.0]), np.array([10_000.0]), np.array([1.0]), np.array([1.0]), 600)
    assert len(df) == 2 and np.allclose(df.cpu_demand, 1)
