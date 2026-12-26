"""Reproduce the headline results from what is stored in the repository.

    python reproduce.py            # about 25 minutes on a laptop, no NEURON
    python reproduce.py --quick    # under 2 minutes: the calibration only

It runs, in order:

1. the calibration to patient recordings, for each fiber model, from the
   stored feature tables (validation/calibrate.py);
2. neural posterior estimation on the calibrated model, against the grid
   (validation/inference.py);
3. the closed-loop experiment on the calibrated simulator
   (control/simulate.py);

and then prints the headline numbers from the files those steps wrote, next
to the patients'. Everything upstream of the stored tables (the finite
element fields, the NEURON thresholds, the surrogates, the agent benchmark)
has its own command in the README of its folder.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FIBERS = {"sweeney": "Sweeney", "mrg": "MRG", "mrg_sensory": "MRG, sensory variant"}


def step(title, *module_and_args):
    start = time.perf_counter()
    print(f"\n=== {title}\n    python -m {' '.join(module_and_args)}", flush=True)
    done = subprocess.run([sys.executable, "-m", *module_and_args], cwd=ROOT, capture_output=True, text=True)
    if done.returncode:
        sys.exit(done.stdout[-3000:] + done.stderr[-3000:])
    print(f"    done in {time.perf_counter() - start:.0f} s")


def headline():
    from control import calibrated
    read = lambda path: json.loads((ROOT / path).read_text())
    runs = {name: read(f"validation/results/calibration_{name}.json") for name in FIBERS}
    patients = runs["mrg"]["predictions"]

    print("\n=== Calibration to patient recordings (Brucker-Hahn et al. 2023), by fiber model")
    for title, pick in (("fitted to the recordings alone", lambda run: run),
                        ("with the fiber count bounded by histology", lambda run: run["with_anatomy"])):
        print(f"\n{title}")
        print(f"{'':<24}{'worst fitted':>14}{'CSF thinning':>22}{'chronaxie (held out)':>30}{'rheobase':>12}")
        for name, label in FIBERS.items():
            run = pick(runs[name])
            worst = max(abs(row["z_best"]) for row in run["fit"].values())
            thin, chron, rheo = (run["parameters"]["csf_change_mm"], run["predictions"]["chronaxie_us"],
                                 run["predictions"]["rheobase_ma"])
            print(f"{label:<24}{worst:>11.1f} SE"
                  f"{thin['median']:>8.1f} mm ({thin['low']:.1f}-{thin['high']:.1f})"
                  f"{chron['median']:>10.0f} us ({chron['low']:.0f}-{chron['high']:.0f}), z {chron['z']:+.1f}"
                  f"{rheo['median']:>9.1f} mA")
        print(f"{'patients':<24}{'':>14}{'':>22}{patients['chronaxie_us']['patients_median']:>10.0f} us"
              f"{'':>20}{patients['rheobase_ma']['patients_median']:>9.1f} mA")

    inference = ROOT / f"validation/results/inference_{calibrated.MODEL}.json"
    if inference.exists():
        result = json.loads(inference.read_text())
        from validation.inference import interval_shift, worst_coverage_error
        posterior = result["posterior"]
        print(f"\n=== Neural posterior estimation against the exact posterior ({FIBERS[calibrated.MODEL]} fiber)")
        print(f"largest shift of a 90% interval end: "
              f"{100 * interval_shift(posterior['network'], posterior['importance_sampling']):.1f}% of the interval's width")
        print(f"classifier telling network draws from exact draws: {result['classifier_accuracy']:.2f} (0.5 is chance)")
        print(f"coverage on {result['synthetic_patients']} synthetic patients: worst error "
              f"{100 * worst_coverage_error(result['coverage']['network']):.1f} percentage points")

    metrics = read("control/results/calibrated/metrics.json")
    fixed, loop = metrics["fixed_current"], metrics["proportional_step"]
    print(f"\n=== Closed loop on the calibrated simulator ({metrics['setup']['pulses']} pulses, posture changes)")
    print(f"{'':<44}{'fixed current':>15}{'closed loop':>14}")
    for label, key in (("pulses above the discomfort-level ECAP [%]", "above_discomfort_pct"),
                       ("pulses within 20% of the target ECAP [%]", "in_window_pct"),
                       ("RMS ECAP error [%]", "rms_error_pct")):
        print(f"{label:<44}{fixed[key]:>15.1f}{loop[key]:>14.1f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--quick", action="store_true", help="the calibration only; print the stored results for the rest")
    args = parser.parse_args()
    from control import calibrated
    for name, label in FIBERS.items():
        step(f"Calibration, {label} fiber", "validation.calibrate", "--model", name, "--reuse")
    if not args.quick:
        step("Neural posterior estimation", "validation.inference", "--model", calibrated.MODEL)
        step("Closed loop", "control.simulate", "--model", "calibrated")
    headline()


if __name__ == "__main__":
    main()
