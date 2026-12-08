"""Single entry point of the project.

    python main.py            full run: every stage at full length (about 15 min)
    python main.py --fast     quick run: shorter simulations (about 6 min)
    python main.py m2 m5      only some stages (m1 .. m5), combinable with --fast

Everything is saved in results/: one figure per stage, metrics.json (all numbers) and
summary.md (requirements vs. results).
"""
import argparse
import json
import os
import time

from src import config as cfg
from src import scenarios as sc

# ---------------------------------------------------------------------------------------
# What each mode runs. "settle" = orbits discarded before computing the statistics.
# ---------------------------------------------------------------------------------------
MODES = {
    "full": dict(m1_tumble=1.0, m1_cw=5, m2_orbits=1.2, m2_dt=cfg.DT_SIM, m3_acq_dt=cfg.DT_SIM,
                 m3_long=10, m4_orbits=4, m5_orbits=4, settle=2),
    "fast": dict(m1_tumble=0.5, m1_cw=2, m2_orbits=1.2, m2_dt=0.1, m3_acq_dt=0.1,
                 m3_long=4, m4_orbits=3, m5_orbits=3, settle=1),
}

STAGES = {
    "m1": ("M1  truth plant checks",
           lambda p: {"free_tumble": sc.stage_m1_free_tumble(p["m1_tumble"]),
                      "cw_vs_nonlinear": sc.stage_m1_formation(p["m1_cw"])}),
    "m2": ("M2  B-dot detumbling",
           lambda p: sc.stage_m2_detumble(p["m2_orbits"], p["m2_dt"])),
    "m3": ("M3  nadir pointing with wheels (ideal attitude sensors)",
           lambda p: {"acquisition": sc.stage_m3_acquisition(dt=p["m3_acq_dt"]),
                      "long_run": sc.stage_m3_long(p["m3_long"])}),
    "m4": ("M4  estimation with real sensors (TRIAD + gyro)",
           lambda p: sc.stage_m4_estimation(p["m4_orbits"], settle_orbits=p["settle"])),
    "m5": ("M5  formation flying",
           lambda p: sc.stage_m5_formation(p["m5_orbits"], settle_orbits=p["settle"])),
}


def requirements_table(M):
    """Compare the results with the requirements of the proposal (only for stages that ran)."""
    rows = []
    def add(name, value, target, ok):
        rows.append((name, value, target, "PASS" if ok else "FAIL"))
    if "m2" in M and M["m2"]["t_below_0p5_orbits"] is not None:
        v = M["m2"]["t_below_0p5_orbits"]
        add("R1 detumble: body rate below 0.5 deg/s", f"{v:.2f} orbits", "within 4 orbits", v <= 4)
    if "m4" in M:
        for key, m in M["m4"].items():
            v = m["pointing_error_95_deg"]
            add(f"R2 chief nadir pointing, 95% [{m['case']}]", f"{v:.2f} deg", "<= 2 deg", v <= 2.0)
    if "m3" in M:
        v = M["m3"]["long_run"]["error_95_deg"]
        add("R2 chief nadir pointing, 95% [ideal sensors]", f"{v:.3f} deg", "<= 2 deg", v <= 2.0)
    if "m5" in M:
        m = M["m5"]
        add("R3 formation: minimum separation", f"{m['min_separation_m']:.0f} m", ">= 250 m", m["min_separation_m"] >= 250)
        v = m["deputy_boresight_error_95_deg"]
        add("R3 deputy line-of-sight pointing, 95%", f"{v:.2f} deg", "<= 3 deg", v <= 3.0)
    hw = []
    if "m3" in M: hw.append(M["m3"]["long_run"]["max_wheel_momentum_mNms"])
    if "m4" in M: hw += [m["max_wheel_momentum_mNms"] for m in M["m4"].values()]
    if "m5" in M: hw.append(M["m5"]["max_wheel_momentum_mNms"])
    if hw:
        add("R4 wheel momentum (max over the runs)", f"{max(hw):.1f} mN m s", f"<= {0.8*cfg.H_W_MAX*1e3:.0f} mN m s",
            max(hw) <= 0.8 * cfg.H_W_MAX * 1e3)
    return rows


def write_summary(path, mode, M, timings):
    lines = [f"# Simulation summary ({mode} mode)", "",
             "| Requirement | Result | Target | Status |", "|---|---|---|---|"]
    rows = requirements_table(M)
    lines += [f"| {a} | {b} | {c} | {d} |" for a, b, c, d in rows]
    if not rows:
        lines += ["| (none: the requirements are checked by stages m2 to m5) | | | |"]
    lines += ["", "Torque and dipole limits are respected by construction (src/actuators.py).", "",
              "Run time per stage: " + ", ".join(f"{k} {v:.0f} s" for k, v in timings.items())]
    if mode == "fast":
        lines += ["", "Note: fast mode uses shorter simulations, so the statistics are less reliable "
                      "than in the full run."]
    open(path, "w").write("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stages", nargs="*", metavar="stage",
                    help="stages to run: " + ", ".join(STAGES) + " (default: all)")
    ap.add_argument("--fast", action="store_true", help="shorter simulations for a quick check")
    args = ap.parse_args()
    unknown = [x for x in args.stages if x not in STAGES]
    if unknown:
        ap.error(f"unknown stage {unknown}; choose from {list(STAGES)}")
    mode = "fast" if args.fast else "full"
    wanted = args.stages or list(STAGES)
    os.makedirs(sc.OUT, exist_ok=True)

    metrics, timings = {}, {}
    for key in wanted:
        title, run = STAGES[key]
        print(f"\n=== {title} ({mode}) ===", flush=True)
        t0 = time.time()
        metrics[key] = run(MODES[mode])
        timings[key] = time.time() - t0
    with open(os.path.join(sc.OUT, "metrics.json"), "w") as f:
        json.dump({"mode": mode, "metrics": metrics}, f, indent=2)
    write_summary(os.path.join(sc.OUT, "summary.md"), mode, metrics, timings)
    print(f"\nDone in {sum(timings.values())/60:.1f} min. Figures, metrics.json and summary.md are in {sc.OUT}/")


if __name__ == "__main__":
    main()
