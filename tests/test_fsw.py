"""Unit tests of the flight software pieces (milestone M3). Run: python -m tests.test_fsw"""
import numpy as np
from src import config as cfg
from src.environment_plant import circular_orbit_initial_state
from src.flight_software import nadir_reference, PointingController, momentum_dumping
from src.utils import (quat_mult, quat_to_dcm, dcm_to_quat, quat_normalize, quat_from_axis_angle, cross3)


def test_quat_dcm_roundtrip():
    rng = np.random.default_rng(0)
    for _ in range(500):
        q = quat_normalize(rng.normal(size=4))
        q2 = dcm_to_quat(quat_to_dcm(q))
        assert min(np.linalg.norm(q - q2), np.linalg.norm(q + q2)) < 1e-12


def test_nadir_reference():
    r, v = circular_orbit_initial_state(u0=0.7)
    q_ref, w_ref = nadir_reference(r, v)
    C = quat_to_dcm(q_ref)
    assert np.allclose(C @ C.T, np.eye(3)) and np.isclose(np.linalg.det(C), 1)
    assert np.allclose(C @ (-r / np.linalg.norm(r)), [0, 0, 1])     # nadir is body +z
    assert np.allclose(w_ref, [0, -cfg.N_ORBIT, 0], atol=1e-12)      # one turn per orbit


def test_zero_error_gives_only_gyro_cancellation():
    """With q = q_ref and w = w_ref the controller should not add any attitude correction."""
    r, v = circular_orbit_initial_state()
    q_ref, w_ref = nadir_reference(r, v)
    ctrl = PointingController()
    hw = np.array([1e-3, -2e-3, 0.5e-3])
    u = ctrl.update(q_ref, w_ref, hw, q_ref, w_ref, 0.1)
    expected = -cross3(w_ref, cfg.J @ w_ref + hw)
    assert np.allclose(u, expected, atol=1e-12)


def test_shortest_rotation():
    """q and -q are the same attitude: the controller must give the same torque."""
    r, v = circular_orbit_initial_state()
    q_ref, w_ref = nadir_reference(r, v)
    q = quat_from_axis_angle([0, 1, 0], np.deg2rad(40)) 
    q = quat_normalize(q)
    u1 = PointingController().update(q, w_ref, np.zeros(3), q_ref, w_ref, 0.1)
    u2 = PointingController().update(-q, w_ref, np.zeros(3), q_ref, w_ref, 0.1)
    assert np.allclose(u1, u2)


def test_dumping_torque_opposes_momentum():
    b = np.array([2e-5, -1e-5, 3e-5]); hw = np.array([5e-3, 2e-3, -4e-3])
    tau = cross3(momentum_dumping(b, hw), b)                    # torque = m x b
    h_perp = hw - (hw @ b) / (b @ b) * b
    assert np.allclose(tau, -cfg.K_H * h_perp, rtol=1e-9, atol=1e-18)


def test_integral_is_off_for_large_errors():
    """During a big slew the integral state must stay at zero (otherwise it winds up and
    causes a large overshoot). For a small error it must integrate."""
    r, v = circular_orbit_initial_state()
    q_ref, w_ref = nadir_reference(r, v)
    big = quat_mult(quat_from_axis_angle([1, 0, 0], np.deg2rad(150)), q_ref)    # 150 deg off
    small = quat_mult(quat_from_axis_angle([1, 0, 0], np.deg2rad(2)), q_ref)    # 2 deg off
    c_big, c_small = PointingController(), PointingController()
    for _ in range(100):
        c_big.update(big, w_ref, np.zeros(3), q_ref, w_ref, 0.1)
        c_small.update(small, w_ref, np.zeros(3), q_ref, w_ref, 0.1)
    assert np.all(c_big.xi == 0.0)
    assert np.abs(c_small.xi).max() > 0.0


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            print(name); fn()
    print("All FSW tests passed.")
