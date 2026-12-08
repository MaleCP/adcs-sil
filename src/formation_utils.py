"""Helpers to compare the Clohessy-Wiltshire model with a full nonlinear two-body propagation."""
import numpy as np
from . import config as cfg
from .environment_plant import (circular_orbit_initial_state, propagate_two_body, cw_propagate,
                                safety_ellipse_initial_state, lvlh_to_eci)
from .utils import lvlh_dcm


def cw_vs_nonlinear(n_orbits=5, dt=1.0, alpha=0.0):
    """Deputy propagated with the CW closed form vs. a full nonlinear two-body orbit."""
    r_c, v_c = circular_orbit_initial_state()
    rel0 = safety_ellipse_initial_state(alpha)
    r_d, v_d = lvlh_to_eci(rel0, r_c, v_c)
    t_list, err, sep = [], [], []
    for k in range(int(n_orbits * cfg.T_ORBIT / dt)):
        r_c, v_c = propagate_two_body(r_c, v_c, dt)
        r_d, v_d = propagate_two_body(r_d, v_d, dt)
        t = (k + 1) * dt
        rel_nl = lvlh_dcm(r_c, v_c) @ (r_d - r_c)
        rel_cw = cw_propagate(rel0, t)[:3]
        t_list.append(t)
        err.append(np.linalg.norm(rel_nl - rel_cw))
        sep.append(np.linalg.norm(rel_nl))
    return np.array(t_list), np.array(err), np.array(sep)
