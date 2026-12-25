"""An Inceptiv-style closed loop: thresholds on the ECAP instead of a target.

    python -m control.inceptiv                # the experiment: about 2 minutes
    python -m control.inceptiv --build        # the simulator for this configuration: about 5 minutes, needs NEURON
    python -m control.inceptiv --reference    # full-model runs it is checked against: about 10 minutes

What is modelled, and where each choice comes from, is in control/README.md.
In short: the published descriptions of Medtronic's closed loop give its
structure (measure the ECAP 50 times a second; lower the current when the
ECAP exceeds an upper threshold, raise it when the ECAP falls below a lower
one, otherwise hold) and how patients were programmed, but not the step
sizes. Those are assumptions here, and the experiment sweeps them.

This is not Medtronic's algorithm and none of its numbers describe the
device.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from control import simulate as loop
from control.plant import EcapPlant

HERE = Path(__file__).parent
DATA_PATH = HERE / "data" / "plant_inceptiv.npz"
REFERENCE_PATH = HERE / "data" / "full_model_reference_inceptiv.json"
RESULTS = HERE / "results" / "inceptiv"

# Electrodes, as (offset along the lead [mm], weight). Contacts are 3 mm long
# and 7 mm apart centre to centre, as on Medtronic's compact 1x8 lead.
PITCH = 7.0
GUARDED_CATHODE = ((0.0, 1.0), (-PITCH, -0.5), (PITCH, -0.5))    # stimulation: Pilitsis et al. 2021
BIPOLAR_RECORDING = ((0.0, 1.0), (PITCH, -1.0))                  # the two contacts at the far end, 35 and 42 mm away


def build(workers=8):
    from control import plant_fem
    plant_fem.build(DATA_PATH, workers, contacts=GUARDED_CATHODE, recording=BIPOLAR_RECORDING)


def reference(workers=8):
    from control import plant_fem
    plant_fem.full_model_reference(REFERENCE_PATH, workers, plant_path=DATA_PATH,
                                   contacts=GUARDED_CATHODE, recording=BIPOLAR_RECORDING)


# --- programming, from the published descriptions -----------------------------
# Perception threshold: taken as the ECAP threshold (Pilitsis et al. 2021 found
# the two agree within 0.5 dB). Discomfort: 1.3 times perception, and the usual
# programmed current 0.89 times perception (Pain Medicine 2025;26:773).
DISCOMFORT_FACTOR = 1.3
PROGRAMMED_FACTOR = 0.89
UPPER_FACTOR = 1.15        # upper threshold: the ECAP midway between perception and discomfort (an assumption)
LOWER_FRACTION = 0.5       # lower threshold, as a fraction of the upper (an assumption)
BAND = 0.10                # scenario A: thresholds at +/-10% of the target (an assumption)
DOWN_STEPS = (1.0, 2.0, 5.0, 10.0, 20.0)     # swept: % of the programmed current per pulse
UP_STEPS = (0.25, 0.5, 1.0, 2.0, 5.0)


def programming(plant):
    """Currents and ECAP levels of the two scenarios, from the plant alone."""
    from validation import compare_posture
    base = plant.baseline
    perception = compare_posture.features(plant, base)["ecap_threshold_ma"]
    discomfort = DISCOMFORT_FACTOR * perception
    upper = plant.ecap(UPPER_FACTOR * perception, base)[0]
    ten_pct = float(np.quantile(plant.thresholds(base), 0.10, method="higher"))
    above = loop.FEM_PROGRAMMED_FACTOR * ten_pct                 # as in control.simulate --model fem
    slope = loop.growth_slope(plant, above, base, half_width=0.1 * above)
    return dict(
        perception_ma=perception, discomfort_ma=discomfort,
        discomfort_ecap_uv=plant.ecap(discomfort, base)[0],
        discomfort_recruited_pct=100 * plant.ecap(discomfort, base)[1],
        below=dict(programmed_ma=PROGRAMMED_FACTOR * perception, upper_uv=upper, lower_uv=LOWER_FRACTION * upper,
                   ecap_at_rest_uv=plant.ecap(PROGRAMMED_FACTOR * perception, base)[0]),
        above=dict(programmed_ma=above, target_uv=plant.ecap(above, base)[0], log_slope_uv=slope * above,
                   max_ma=loop.FEM_MAX_FACTOR * above, multiple_of_perception=above / perception,
                   recruited_pct=100 * plant.ecap(above, base)[1]),
    )


def score_below(trace, setup):
    """Scenario B has nothing to hold at rest, so it is scored on excursions."""
    ecap, recruited = trace["ecap"], 100 * trace["recruited"]
    programmed = setup["below"]["programmed_ma"]
    return dict(
        above_discomfort_ecap_pct=float(100 * np.mean(ecap > setup["discomfort_ecap_uv"])),
        above_discomfort_recruitment_pct=float(100 * np.mean(recruited > setup["discomfort_recruited_pct"])),
        above_upper_threshold_pct=float(100 * np.mean(ecap > setup["below"]["upper_uv"])),
        ecap_max_uv=float(ecap.max()), ecap_mean_uv=float(ecap.mean()), ecap_sd_uv=float(ecap.std()),
        recruited_max_pct=float(recruited.max()),
        at_programmed_current_pct=float(100 * np.mean(np.isclose(trace["current"], programmed))),
        mean_current_pct_of_programmed=float(100 * trace["current"].mean() / programmed),
        current_min_ma=float(trace["current"].min()),
    )


def experiment(plant, noise_uv=loop.NOISE_UV, sweep_steps=True):
    setup = programming(plant)
    t = np.arange(0.0, loop.DURATION_S, 1.0 / loop.RATE_HZ)
    csf = loop.csf_scenario(t, plant.baseline)
    a, b = setup["above"], setup["below"]

    # A: programmed above perception, where there is an ECAP to hold
    band = dict(upper_uv=(1 + BAND) * a["target_uv"], lower_uv=(1 - BAND) * a["target_uv"])
    make_a = {
        "fixed_current": lambda: loop.FixedCurrent(a["programmed_ma"]),
        "target_tracking": lambda: loop.ProportionalStepController(a["target_uv"], a["log_slope_uv"], loop.DEFAULT_GAIN,
                                                                  a["programmed_ma"], a["max_ma"]),
        "thresholds_return_to_programmed": lambda: loop.ThresholdController(programmed_ma=a["programmed_ma"], **band),
        "thresholds_may_exceed_programmed": lambda: loop.ThresholdController(programmed_ma=a["programmed_ma"],
                                                                            ceiling_ma=a["max_ma"], **band),
    }
    traces_a = {name: loop.run(plant, make(), csf, noise_uv) for name, make in make_a.items()}

    # B: programmed below perception, the usual Inceptiv programming
    thresholds = dict(upper_uv=b["upper_uv"], lower_uv=b["lower_uv"])
    make_b = {
        "fixed_current": lambda: loop.FixedCurrent(b["programmed_ma"]),
        "thresholds_return_to_programmed": lambda: loop.ThresholdController(programmed_ma=b["programmed_ma"], **thresholds),
    }
    traces_b = {name: loop.run(plant, make(), csf, noise_uv) for name, make in make_b.items()}

    # the step sizes are not published: sweep them
    sweep = []
    for down in DOWN_STEPS if sweep_steps else ():
        for up in UP_STEPS:
            below = loop.run(plant, loop.ThresholdController(programmed_ma=b["programmed_ma"], down_pct=down,
                                                             up_pct=up, **thresholds), csf, noise_uv)
            above = loop.run(plant, loop.ThresholdController(programmed_ma=a["programmed_ma"], down_pct=down,
                                                             up_pct=up, **band), csf, noise_uv)
            sweep.append(dict(down_pct=down, up_pct=up,
                              below_above_discomfort_ecap_pct=score_below(below, setup)["above_discomfort_ecap_pct"],
                              below_at_programmed_current_pct=score_below(below, setup)["at_programmed_current_pct"],
                              above_in_window_pct=loop.summarize(above, a["target_uv"])["in_window_pct"],
                              above_overstimulated_pct=loop.summarize(above, a["target_uv"])["overstimulated_pct"]))

    metrics = dict(
        setup=dict(setup, rate_hz=loop.RATE_HZ, duration_s=loop.DURATION_S, pulses=len(t), noise_uv=noise_uv,
                   baseline_csf_mm=plant.baseline, csf_min_mm=float(csf.min()), csf_max_mm=float(csf.max()),
                   down_pct=loop.DOWN_PCT, up_pct=loop.UP_PCT, above_band=band,
                   stimulation="guarded cathode", recording="bipolar, 35 and 42 mm from the cathode"),
        above_perception={name: dict(loop.summarize(trace, a["target_uv"]),
                                     ecap_mean_uv=float(trace["ecap"].mean()), ecap_sd_uv=float(trace["ecap"].std()),
                                     at_programmed_current_pct=float(100 * np.mean(np.isclose(trace["current"],
                                                                                              a["programmed_ma"]))))
                          for name, trace in traces_a.items()},
        below_perception={name: score_below(trace, setup) for name, trace in traces_b.items()},
        step_sweep=sweep,
        plant_validation=loop.validate(plant, REFERENCE_PATH) if REFERENCE_PATH.exists() else [],
    )
    return metrics, t, csf, traces_a, traces_b


# --- figure -----------------------------------------------------------------

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"


def plot(t, csf, traces, lines, path, plt, title):
    """Posture, current and ECAP against time. `traces` maps a label to
    (trace, color); `lines` maps a label to an ECAP level."""
    fig, axes = plt.subplots(3, 1, figsize=(9.0, 6.4), sharex=True, height_ratios=[1, 1.4, 2])
    for ax in axes:
        loop._style(ax)
    axes[0].plot(t, csf, color=loop.MUTED, lw=1.5)
    axes[0].set_ylabel("Dorsal CSF\nthickness (mm)")
    for when, what in ((11, "lies down"), (26, "gets up"), (35, "coughs"), (49.5, "walks")):
        axes[0].annotate(what, (when, csf.max()), xytext=(0, 6), textcoords="offset points", ha="center",
                         fontsize=9, color=loop.MUTED)
    for label, (trace, color) in traces.items():
        axes[1].plot(t, trace["current"], color=color, lw=1.5)
        axes[2].plot(t, trace["ecap"], color=color, lw=1.2, label=label)
    axes[1].set_ylabel("Current (mA)")
    axes[2].set_ylabel("ECAP (µV)")
    axes[2].set_xlabel("Time (s)")
    axes[2].set_ylim(bottom=0)
    axes[2].set_xlim(0, loop.DURATION_S)
    axes[2].legend(loc="upper right", frameon=False, fontsize=9, labelcolor=loop.MUTED)
    close = 0.08 * axes[2].get_ylim()[1]             # labels of levels this close are nudged apart
    levels = sorted(lines.items(), key=lambda item: item[1])
    for k, (label, level) in enumerate(levels):
        nudge = 0
        if k + 1 < len(levels) and levels[k + 1][1] - level < close:
            nudge = -5
        elif k > 0 and level - levels[k - 1][1] < close:
            nudge = 5
        axes[2].axhline(level, color=loop.MUTED, lw=1, ls=(0, (4, 3)))
        axes[2].annotate(label, (loop.DURATION_S, level), xytext=(5, nudge), textcoords="offset points",
                         va="center", fontsize=9, color=loop.MUTED, annotation_clip=False)
    fig.suptitle(title, x=0.01, ha="left", fontsize=12, color=loop.INK)
    fig.tight_layout(rect=(0, 0, 0.87, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    plant = EcapPlant(DATA_PATH)
    metrics, t, csf, traces_a, traces_b = experiment(plant)
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "metrics.json").write_text(json.dumps(metrics, indent=2))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    setup = metrics["setup"]
    plot(t, csf, {"Fixed current": (traces_b["fixed_current"], ORANGE),
                  "Thresholds (Inceptiv-style)": (traces_b["thresholds_return_to_programmed"], BLUE)},
         {"discomfort": setup["discomfort_ecap_uv"], "upper threshold": setup["below"]["upper_uv"],
          "lower threshold": setup["below"]["lower_uv"]},
         RESULTS / "below_perception.png", plt, "Programmed just below perception: the loop acts only when an ECAP appears")
    plot(t, csf, {"Fixed current": (traces_a["fixed_current"], ORANGE),
                  "Thresholds (Inceptiv-style)": (traces_a["thresholds_return_to_programmed"], BLUE),
                  "Target tracking (Evoke-style)": (traces_a["target_tracking"], AQUA)},
         {"target": setup["above"]["target_uv"]},
         RESULTS / "above_perception.png", plt, "Programmed above perception: thresholds against a target")

    print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in setup.items() if not isinstance(v, dict)})
    print("below:", {k: round(v, 2) for k, v in setup["below"].items()})
    print("above:", {k: round(v, 2) for k, v in setup["above"].items()})
    for name, m in metrics["above_perception"].items():
        print(f"A {name:34s}", {k: round(v, 1) for k, v in m.items()})
    for name, m in metrics["below_perception"].items():
        print(f"B {name:34s}", {k: round(v, 1) for k, v in m.items()})
    for row in metrics["step_sweep"]:
        print("  ", row)
    for r in metrics["plant_validation"]:
        print(f"   {r['posture']:9s} {r['current_ma']:4.1f} mA: fired {r['plant_fired']} vs {r['fired']}, "
              f"ECAP {r['plant_ecap_uv']:.1f} vs {r['ecap_uv']:.1f} uV ({r['ecap_error_pct']:+.1f} %)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--build", action="store_true", help="build the simulator for this electrode configuration")
    parser.add_argument("--reference", action="store_true", help="run the full model at a few operating points")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.build:
        build(args.workers)
    elif args.reference:
        reference(args.workers)
    else:
        main()
