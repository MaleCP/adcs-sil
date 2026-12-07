"""Tests for formation flying (milestone M5). Run: python -m tests.test_formation"""
import numpy as np
from src import config as cfg
from src.environment_plant import (TruthPlant, circular_orbit_initial_state, lvlh_to_eci,
                                   safety_ellipse_initial_state, cw_propagate)
from src.flight_software import RelativeNav, los_reference
from src.utils import quat_to_dcm


def test_truth_plant_runs_and_keeps_formation():
    p = TruthPlant([0, 0, 0, 1], [0, 0, 0], [0, 0, 0, 1], [0, 0, 0])
    for _ in range(100):
        p.step(0.1)
    r_d, _ = p.deputy_eci()
    sep_eci = np.linalg.norm(r_d - p.r_c)
    assert abs(sep_eci - np.linalg.norm(p.rel[:3])) < 1e-3       # LVLH distance = inertial distance
    assert abs(p.t - 10.0) < 1e-9


def _ref_at(t, rel0):
    r_c, v_c = circular_orbit_initial_state(u0=cfg.N_ORBIT * t)   # exact circular orbit
    rel = cw_propagate(rel0, t)
    r_d, v_d = lvlh_to_eci(rel, r_c, v_c)
    return rel, r_c, r_d, v_d


def test_los_reference_points_at_chief_and_has_right_rate():
    rel0 = safety_ellipse_initial_state(alpha=0.7)
    t, h = 1234.0, 0.5
    rel, r_c, r_d, v_d = _ref_at(t, rel0)
    q, w = los_reference(rel, r_d, v_d, cfg.DT_FSW, cfg.N_ORBIT)
    C = quat_to_dcm(q)
    los = (r_c - r_d) / np.linalg.norm(r_c - r_d)
    ang = np.rad2deg(np.arccos(np.clip((C.T @ [0, 0, 1]) @ los, -1, 1)))
    assert ang < 0.01, f"boresight error {ang} deg"
    # rate: numerical derivative of the reference DCM built from the true states
    rel2, _, r_d2, v_d2 = _ref_at(t + h, rel0)
    q2, _ = los_reference(rel2, r_d2, v_d2, cfg.DT_FSW, cfg.N_ORBIT)
    C2 = quat_to_dcm(q2)
    S = -((C2 - C) / h) @ C.T
    w_num = np.array([S[2, 1], S[0, 2], S[1, 0]])
    print(f"  reference rate {np.linalg.norm(w)*1e3:.3f} mrad/s, difference to numerical {np.linalg.norm(w-w_num)*1e6:.1f} urad/s")
    assert np.linalg.norm(w - w_num) < 2e-5


def test_relative_nav_converges():
    rel0 = safety_ellipse_initial_state(alpha=0.3)
    nav, rng = RelativeNav(), np.random.default_rng(0)
    pe, ve = [], []
    for k in range(20000):                                    # 2000 s at 10 Hz
        t = (k + 1) * cfg.DT_FSW
        truth = cw_propagate(rel0, t)
        x = nav.update(truth[:3] + rng.normal(0, cfg.REL_POS_NOISE, 3))
        if t > 1000:
            pe.append(np.linalg.norm(x[:3] - truth[:3])); ve.append(np.linalg.norm(x[3:] - truth[3:]))
    print(f"  relative nav: mean position error {np.mean(pe):.2f} m, velocity error {np.mean(ve)*100:.1f} cm/s")
    assert np.mean(pe) < 0.5 and np.mean(ve) < 0.05


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            print(name); fn()
    print("All formation tests passed.")
