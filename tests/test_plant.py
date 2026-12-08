"""Validation tests of the truth plant (milestone M1).
Run with:  python -m tests.test_plant   (or pytest)
"""
import numpy as np
from src import config as cfg
from src.environment_plant import (SatelliteAttitude, circular_orbit_initial_state,
                                   propagate_two_body, cw_propagate,
                                   safety_ellipse_initial_state, lvlh_to_eci,
                                   gravity_gradient_torque, magnetic_field_eci)
from src.utils import quat_mult, quat_to_dcm, quat_normalize, lvlh_dcm
from src.formation_utils import cw_vs_nonlinear


def test_quaternion_algebra():
    rng = np.random.default_rng(1)
    q = quat_normalize(rng.normal(size=4))
    p = quat_normalize(rng.normal(size=4))
    assert np.allclose(quat_to_dcm(quat_mult(q, p)), quat_to_dcm(q) @ quat_to_dcm(p))
    C = quat_to_dcm(q)
    assert np.allclose(C @ C.T, np.eye(3)) and np.isclose(np.linalg.det(C), 1.0)


def _free_run(with_wheel_torque, T=600.0):
    """Tumbling satellite, no external torque. Total angular momentum must be constant."""
    sat = SatelliteAttitude([0.1, 0.2, 0.3, 0.9], np.deg2rad([10, -7, 5]),
                            hw0=[2e-3, -1e-3, 3e-3], disturbances=False)
    r, v = circular_orbit_initial_state()
    H0, E_free = sat.angular_momentum_eci(), None
    n = int(T / cfg.DT_SIM)
    for k in range(n):
        u = np.zeros(3)
        if with_wheel_torque:      # internal torque only: should not change total H
            tk = k * cfg.DT_SIM     # zero-mean torques, so wheel momentum stays realistic
            u = 2e-4 * np.array([np.sin(0.3 * tk), np.cos(0.2 * tk), -np.sin(0.1 * tk)])
        sat.step(cfg.DT_SIM, r, k * cfg.DT_SIM, u_w=u)
    return np.linalg.norm(sat.angular_momentum_eci() - H0) / np.linalg.norm(H0), \
        abs(np.linalg.norm(sat.q) - 1)


def test_momentum_conservation_free():
    dH, dq = _free_run(False)
    print(f"  free tumble:      relative H drift = {dH:.2e}, |q|-1 = {dq:.1e}")
    assert dH < 1e-9 and dq < 1e-12


def test_momentum_conservation_with_wheels():
    dH, dq = _free_run(True)
    print(f"  with wheel torque: relative H drift = {dH:.2e}, |q|-1 = {dq:.1e}")
    assert dH < 1e-9 and dq < 1e-12


def test_orbit_circular():
    r, v = circular_orbit_initial_state()
    h0, e0 = np.cross(r, v), 0.5 * v @ v - cfg.MU / np.linalg.norm(r)
    steps = int(cfg.T_ORBIT / 1.0)
    for _ in range(steps):
        r, v = propagate_two_body(r, v, 1.0)
    h, e = np.cross(r, v), 0.5 * v @ v - cfg.MU / np.linalg.norm(r)
    print(f"  period = {cfg.T_ORBIT:.1f} s, energy drift = {abs(e/e0-1):.1e}, "
          f"|h| drift = {abs(np.linalg.norm(h)/np.linalg.norm(h0)-1):.1e}")
    assert abs(e / e0 - 1) < 1e-10 and abs(np.linalg.norm(h) / np.linalg.norm(h0) - 1) < 1e-10


def test_cw_vs_nonlinear():
    t, err, sep = cw_vs_nonlinear(n_orbits=5)
    print(f"  CW vs nonlinear (5 orbits): max error = {err.max()*100:.1f} cm, "
          f"separation range = [{sep.min():.0f}, {sep.max():.0f}] m")
    assert sep.min() > 200.0          # stays safe even with the nonlinear model
    assert err.max() < 5.0            # CW error below 5 m (ellipse is 500 m wide)


def test_disturbance_magnitudes():
    r, _ = circular_orbit_initial_state()
    q = quat_normalize([0.3, 0.1, -0.2, 0.9])
    C = quat_to_dcm(q)
    tau_gg = np.linalg.norm(gravity_gradient_torque(C @ r))
    b = magnetic_field_eci(r, 0.0)
    tau_m = np.linalg.norm(np.cross(cfg.M_RES, C @ b))
    print(f"  gravity gradient = {tau_gg:.1e} N m, residual dipole = {tau_m:.1e} N m, "
          f"|B| = {np.linalg.norm(b)*1e6:.1f} uT")
    assert 1e-9 < tau_gg < 1e-6 and 1e-8 < tau_m < 1e-6


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            print(name)
            fn()
    print("All plant tests passed.")
