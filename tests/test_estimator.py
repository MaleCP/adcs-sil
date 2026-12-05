"""Tests of the attitude estimation pieces (milestone M4). Run: python -m tests.test_estimator"""
import numpy as np
from src import config as cfg
from src import models
from src.environment_plant import circular_orbit_initial_state
from src.flight_software import triad, AttitudeEstimator
from src.utils import quat_normalize, quat_to_dcm, quat_mult, quat_inv, quat_xi, rk4_step


def test_triad_exact_with_perfect_vectors():
    rng = np.random.default_rng(3)
    q = quat_normalize(rng.normal(size=4)); C = quat_to_dcm(q)
    r, _ = circular_orbit_initial_state(u0=1.0)
    b_i = models.magnetic_field_eci(r, 0.0)
    s_i = cfg.SUN_DIR_ECI
    q_t = triad(C @ s_i, C @ b_i, s_i, b_i)
    assert min(np.linalg.norm(q_t - q), np.linalg.norm(q_t + q)) < 1e-9


def test_triad_rejects_parallel_vectors():
    v = np.array([1.0, 0.2, 0.1])
    assert triad(v, 2 * v, v, 2 * v) is None


def test_gyro_propagation_matches_integration():
    """q_new = dq (x) q (body rates) must agree with integrating q_dot = 0.5 Xi(q) w."""
    q = quat_normalize(np.array([0.2, -0.4, 0.5, 0.7])); w = np.array([0.1, -0.05, 0.08])
    x = q.copy()
    for _ in range(1000):
        x = rk4_step(lambda s: 0.5 * quat_xi(s) @ w, x, 1e-3)
    th = np.linalg.norm(w)
    dq = np.concatenate([w / th * np.sin(th / 2), [np.cos(th / 2)]])
    assert np.allclose(quat_mult(dq, q), x, atol=1e-12)


def test_estimator_holds_attitude_with_perfect_sensors():
    """Perfect gyro and TRIAD, no bias: the estimate must follow the true attitude."""
    est = AttitudeEstimator(dt=0.1)
    q = quat_normalize(np.array([0.1, 0.5, -0.3, 0.8])); w = np.array([0.002, -0.001, 0.003])
    r, _ = circular_orbit_initial_state()
    saved = (cfg.DIPOLE_TILT_MODEL, cfg.B0_MODEL)
    cfg.DIPOLE_TILT_MODEL, cfg.B0_MODEL = cfg.DIPOLE_TILT, cfg.B0
    try:
        for k in range(200):
            C = quat_to_dcm(q)
            est.update(w, C @ cfg.SUN_DIR_ECI, C @ models.magnetic_field_eci(r, 0.0), 0.0, r)
            th = np.linalg.norm(w) * 0.1
            dq = np.concatenate([w / np.linalg.norm(w) * np.sin(th / 2), [np.cos(th / 2)]])
            q = quat_normalize(quat_mult(dq, q))
    finally:
        cfg.DIPOLE_TILT_MODEL, cfg.B0_MODEL = saved
    q_e = quat_mult(est.q, quat_inv(q))
    assert np.rad2deg(2 * np.arccos(min(1, abs(q_e[3])))) < 0.01
    assert np.linalg.norm(est.bias) < 1e-6


def test_eclipse_fraction():
    """Worst-case eclipse (beta = 0, 500 km) should last about 37.8% of the orbit."""
    n, ecl = 2000, 0
    for k in range(n):
        r, _ = circular_orbit_initial_state(u0=2 * np.pi * k / n)
        ecl += models.in_eclipse(r)
    assert abs(ecl / n - 0.378) < 0.005


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            print(name); fn()
    print("All estimator tests passed.")
