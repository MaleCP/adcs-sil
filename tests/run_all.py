"""Runs every unit test of the project:  python -m tests.run_all
(Takes about a minute, most of it in the plant tests.)"""
import importlib
import time

MODULES = ["tests.test_plant", "tests.test_fsw", "tests.test_estimator",
           "tests.test_formation", "tests.test_decoupling"]


def main():
    total, failed = 0, []
    for name in MODULES:
        mod = importlib.import_module(name)
        for fn_name in sorted(n for n in dir(mod) if n.startswith("test_")):
            total += 1
            t0 = time.time()
            try:
                getattr(mod, fn_name)()
                print(f"PASS  {name}.{fn_name}  ({time.time()-t0:.1f} s)")
            except Exception as exc:                      # report and keep going
                failed.append(f"{name}.{fn_name}")
                print(f"FAIL  {name}.{fn_name}: {exc!r}")
    print(f"\n{total - len(failed)}/{total} tests passed")
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
