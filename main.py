"""Single entry point of the project:  python main.py
Right now it only runs milestone M1 (truth plant validation). Later milestones
(B-dot, pointing, FSW, formation) will be added here as new stages."""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src import config as cfg
from src.environment_plant import (SatelliteAttitude, circular_orbit_initial_state,
                                   propagate_two_body, gravity_gradient_torque,
                                   magnetic_field_eci)
from src.utils import quat_to_dcm
from tests.test_plant import cw_vs_nonlinear

OUT = "results"
os.makedirs(OUT, exist_ok=True)


def stage_m1_free_tumble(n_orbits=1):
    """Uncontrolled tumbling CubeSat with disturbances on, to look at the truth plant."""
    sat = SatelliteAttitude([0, 0, 0, 1], np.deg2rad([5, -3, 4]))
    r, v = circular_orbit_initial_state()
    dt, t = 0.1, 0.0          # slow rates here, so a coarser step is fine for the demo
    log = {k: [] for k in ("t", "w", "tau_gg", "tau_res", "b")}
    for k in range(int(n_orbits * cfg.T_ORBIT / dt)):
        if k % 10 == 0:                      # log at 1 Hz
            C = quat_to_dcm(sat.q)
            b = magnetic_field_eci(r, t)
            log["t"].append(t)
            log["w"].append(np.rad2deg(sat.w))
            log["tau_gg"].append(np.linalg.norm(gravity_gradient_torque(C @ r)))
            log["tau_res"].append(np.linalg.norm(np.cross(cfg.M_RES, C @ b)))
            log["b"].append(np.linalg.norm(b) * 1e6)
        sat.step(dt, r, t)
        r, v = propagate_two_body(r, v, dt)
        t += dt
    t_orb = np.array(log["t"]) / 60
    fig, ax = plt.subplots(3, 1, figsize=(8, 8), sharex=True)
    ax[0].plot(t_orb, np.array(log["w"]))
    ax[0].set_ylabel("body rate [deg/s]"); ax[0].legend(["x", "y", "z"])
    ax[1].semilogy(t_orb, log["tau_gg"], label="gravity gradient")
    ax[1].semilogy(t_orb, log["tau_res"], label="residual dipole")
    ax[1].set_ylabel("disturbance torque [N m]"); ax[1].legend()
    ax[2].plot(t_orb, log["b"])
    ax[2].set_ylabel("|B| [uT]"); ax[2].set_xlabel("time [min]")
    for a in ax: a.grid(alpha=0.3)
    fig.suptitle("M1: uncontrolled tumble with disturbances (1 orbit)")
    fig.tight_layout(); fig.savefig(f"{OUT}/m1_free_tumble.png", dpi=150); plt.close(fig)


def stage_m1_formation(n_orbits=5):
    t, err, sep = cw_vs_nonlinear(n_orbits=n_orbits)
    fig, ax = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    ax[0].plot(t / cfg.T_ORBIT, err)
    ax[0].set_ylabel("|CW - nonlinear| [m]")
    ax[1].plot(t / cfg.T_ORBIT, sep)
    ax[1].axhline(250, color="r", ls="--", label="250 m limit")
    ax[1].set_ylabel("separation [m]"); ax[1].set_xlabel("orbits"); ax[1].legend()
    for a in ax: a.grid(alpha=0.3)
    fig.suptitle("M1: CW model vs nonlinear two-body relative motion")
    fig.tight_layout(); fig.savefig(f"{OUT}/m1_cw_vs_nonlinear.png", dpi=150); plt.close(fig)
    print(f"CW error after {n_orbits} orbits: max {err.max()*100:.1f} cm; "
          f"separation min {sep.min():.0f} m")


if __name__ == "__main__":
    stage_m1_free_tumble()
    stage_m1_formation()
    print(f"Figures saved in {OUT}/")
