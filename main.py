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
import sys
from src.utils import quat_to_dcm
from src.sensors import Magnetometer
from src.flight_software import FlightSoftware
from src.actuators import limit_magnetorquers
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


def stage_m2_detumble(n_orbits=1.2):
    """B-dot detumbling. The plant runs at 100 Hz, the flight software at 10 Hz.
    Every 10 plant steps the FSW reads the (noisy) magnetometer and sends a new command,
    which is held constant until the next FSW call (zero-order hold)."""
    sat = SatelliteAttitude([0, 0, 0, 1], np.deg2rad([10, 10, 10]))   # initial tumble
    r, v = circular_orbit_initial_state()
    mag = Magnetometer()
    fsw = FlightSoftware(k_bdot=cfg.K_BDOT)
    dt, t = cfg.DT_SIM, 0.0
    n_fsw = round(cfg.DT_FSW / cfg.DT_SIM)          # plant steps per FSW step (= 10)
    m_applied = np.zeros(3)
    log = {"t": [], "w": [], "m": []}
    for k in range(int(n_orbits * cfg.T_ORBIT / dt)):
        if k % n_fsw == 0:                          # ---- flight software tick ----
            b_true_body = quat_to_dcm(sat.q) @ magnetic_field_eci(r, t)
            packet = {"b_body": mag.measure(b_true_body)}      # only noisy data goes in
            cmd = fsw.step(packet)
            m_applied = limit_magnetorquers(cmd["m_mtq"])      # hardware limits
        sat.step(dt, r, t, m_mtq=m_applied)                    # ---- truth plant ----
        r, v = propagate_two_body(r, v, dt)
        t += dt
        if k % 100 == 0:                            # log at 1 Hz (truth values, for plots only)
            log["t"].append(t); log["w"].append(np.rad2deg(sat.w)); log["m"].append(m_applied.copy())
    t_min = np.array(log["t"]) / 60
    w = np.array(log["w"]); w_norm = np.linalg.norm(w, axis=1)
    below = np.where(w_norm < 0.5)[0]
    t_hit = None
    for i in below:                                  # first time it stays below 0.5 deg/s
        if np.all(w_norm[i:] < 0.5):
            t_hit = log["t"][i]; break
    fig, ax = plt.subplots(3, 1, figsize=(8, 8), sharex=True)
    ax[0].plot(t_min, w); ax[0].set_ylabel("body rate [deg/s]"); ax[0].legend(["x", "y", "z"])
    ax[1].semilogy(t_min, w_norm, label="|w|")
    ax[1].axhline(0.5, color="r", ls="--", label="0.5 deg/s requirement")
    ax[1].set_ylabel("|w| [deg/s]"); ax[1].legend()
    ax[2].plot(t_min, np.array(log["m"])); ax[2].set_ylabel("magnetorquer dipole [A m^2]")
    ax[2].axhline(cfg.M_MTQ_MAX, color="k", ls=":"); ax[2].axhline(-cfg.M_MTQ_MAX, color="k", ls=":")
    ax[2].set_xlabel("time [min]")
    for a in ax: a.grid(alpha=0.3)
    fig.suptitle(f"M2: B-dot detumbling (k = {cfg.K_BDOT:.0e})")
    fig.tight_layout(); fig.savefig(f"{OUT}/m2_detumble.png", dpi=150); plt.close(fig)
    if t_hit is None:
        print("M2: |w| did NOT stay below 0.5 deg/s")
    else:
        print(f"M2: |w| stays below 0.5 deg/s from t = {t_hit/60:.1f} min "
              f"({t_hit/cfg.T_ORBIT:.2f} orbits), final |w| = {w_norm[-1]:.2f} deg/s")


if __name__ == "__main__":
    stages = {"m1": [stage_m1_free_tumble, stage_m1_formation],
              "m2": [stage_m2_detumble]}
    wanted = sys.argv[1:] or list(stages)           # python main.py m2  -> only M2
    for name in wanted:
        for stage in stages[name]:
            stage()
    print(f"Figures saved in {OUT}/")
