"""Closed-loop versus fixed-current stimulation through a posture scenario.

    python -m control.simulate --model calibrated   # the model calibrated to patient recordings
    python -m control.simulate                      # uniform-medium simulator
    python -m control.simulate --model fem          # finite-element simulator, small block of Sweeney fibers

Needs control/data/plant_calibrated.npz (see control/calibrated.py), plant.npz
(control/plant.py) or plant_fem.npz (control/plant_fem.py). Writes
metrics.json and two figures to control/results/calibrated/, control/results/
or control/results/fem/.
"""
import argparse
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np

from control.plant import BASELINE_MM, DATA_PATH, EcapPlant

HERE = Path(__file__).parent

RATE_HZ = 50.0             # stimulation rate; the ECAP is measured after every pulse
DURATION_S = 60.0
PROGRAMMED_MA = 5.5        # current programmed at the baseline posture
NOISE_UV = 5.0             # standard deviation of the ECAP measurement noise
MAX_MA = 15.0              # hard limit on the stimulus current
MIN_MA = 0.1
DEFAULT_GAIN = 0.5         # loop gain of the proportional-step controller
WINDOW = 0.2               # "in window" = within +/-20 % of the target
OVER, UNDER = 1.5, 0.5     # over- and under-stimulation, as multiples of the target

# Finite-element simulator: posture is the dorsal CSF thickness. The scenario
# keeps its shape, with lying down taking the CSF from the reference 3.2 mm to
# 2.0 mm (both from Brucker-Hahn et al. 2023). The current is programmed
# between perception and discomfort as that paper's model defines them: 1.2
# times the current that recruits 10% of the fibers (discomfort is 1.4 times).
FEM_LYING_DCSF = 2.0
FEM_PROGRAMMED_FACTOR = 1.2
FEM_MAX_FACTOR = 3.0       # current limit, as a multiple of the programmed current

# Calibrated simulator: the scenario runs between the calibrated seated and
# lying CSF thicknesses. The target is half the patients' median ECAP at
# discomfort, and the current programmed is the one that gives it when seated.
# The ECAPs are tens of times smaller than in the two earlier simulators, so
# the measurement noise is set lower; 2 uV per pulse is an assumption, and
# main() reports what 1 and 5 uV do.
CALIBRATED_TARGET_FRACTION = 0.5
CALIBRATED_NOISE_UV = 2.0
CALIBRATED_NOISE_SWEEP_UV = (0.0, 1.0, 2.0, 5.0)

# Threshold controller: change in current per pulse, as a percentage of the
# programmed current. Assumptions; see control/README.md.
DOWN_PCT = 5.0
UP_PCT = 1.0


# --- posture scenario ------------------------------------------------------

def _ramp(t, start, end):
    """Smooth 0 -> 1 step between two times."""
    x = np.clip((t - start) / (end - start), 0.0, 1.0)
    return 0.5 - 0.5 * np.cos(np.pi * x)


def posture(t):
    """Lead-to-cord distance [mm] over time [s]. Synthetic and illustrative:
    the baseline and lying-down distances are the README's far and near
    postures; the timing and the smaller movements are made up."""
    d = np.full_like(t, BASELINE_MM)
    d -= 1.5 * (_ramp(t, 10, 12) - _ramp(t, 25, 27))             # lie down, get up
    d -= 1.2 * np.exp(-0.5 * ((t - 35.0) / 0.08) ** 2)           # cough
    d += 0.3 * np.sin(2 * np.pi * 2.0 * t) * (_ramp(t, 45, 46) - _ramp(t, 54, 55))   # walking
    d += 0.1 * np.sin(2 * np.pi * 0.25 * t)                      # breathing
    d += 0.03 * np.sin(2 * np.pi * 1.2 * t)                      # heartbeat
    return d


def csf_scenario(t, baseline, lying=FEM_LYING_DCSF):
    """The same scenario as dorsal CSF thickness [mm]: lying down takes it
    from `baseline` to `lying`, and the smaller movements scale to match."""
    return baseline + (baseline - lying) / 1.5 * (posture(t) - BASELINE_MM)


# --- controllers -----------------------------------------------------------

class FixedCurrent:
    """Open loop: the programmed current, whatever the ECAP does."""

    def __init__(self, current_ma=PROGRAMMED_MA):
        self.current = current_ma

    def update(self, measured_uv):
        return self.current


class FixedStepController:
    """Integral control in mA: each pulse, change the current by an amount
    proportional to the ECAP error.

    `slope` [uV per mA] is the plant's ECAP growth at the baseline posture, so
    `gain` is the loop gain there. The growth curve is steeper when the cord is
    closer, so the loop gain rises with it.
    """

    def __init__(self, target_uv, slope_uv_per_ma, gain, start_ma=PROGRAMMED_MA, max_ma=MAX_MA):
        self.target, self.step, self.current = target_uv, gain / slope_uv_per_ma, start_ma
        self.max = max_ma

    def update(self, measured_uv):
        self.current = float(np.clip(self.current + self.step * (self.target - measured_uv),
                                     MIN_MA, self.max))
        return self.current


class ProportionalStepController:
    """Integral control in log-current: each pulse, change the current by a
    *percentage* proportional to the ECAP error.

    `log_slope` [uV per unit of ln(current)] is the plant's ECAP growth per
    relative change in current. It is nearly the same in every posture (a
    closer cord needs less current but responds more steeply), so `gain` is
    the loop gain everywhere.
    """

    def __init__(self, target_uv, log_slope_uv, gain=DEFAULT_GAIN, start_ma=PROGRAMMED_MA, max_ma=MAX_MA):
        self.target, self.step, self.current = target_uv, gain / log_slope_uv, start_ma
        self.max = max_ma

    def update(self, measured_uv):
        step = np.clip(self.step * (self.target - measured_uv), -0.5, 0.5)   # at most ~x1.65 per pulse
        self.current = float(np.clip(self.current * np.exp(step), MIN_MA, self.max))
        return self.current


class ThresholdController:
    """Two thresholds on the ECAP instead of a target, the structure published
    for Medtronic's Inceptiv: above `upper_uv` lower the current, below
    `lower_uv` raise it, in between hold.

    Each step is a fixed percentage of the programmed current. With
    `ceiling_ma` left at the programmed current the loop only takes current
    away and gives it back; with a higher ceiling it can also add current when
    the ECAP is small. The published descriptions give no step sizes, so
    `down_pct` and `up_pct` are assumptions.
    """

    def __init__(self, upper_uv, lower_uv, programmed_ma, down_pct=DOWN_PCT, up_pct=UP_PCT, ceiling_ma=None,
                 floor_ma=MIN_MA):
        if lower_uv > upper_uv:
            raise ValueError("the lower threshold is above the upper threshold")
        self.upper, self.lower, self.current = upper_uv, lower_uv, programmed_ma
        self.down, self.up = programmed_ma * down_pct / 100, programmed_ma * up_pct / 100
        self.ceiling = programmed_ma if ceiling_ma is None else ceiling_ma
        self.floor = floor_ma

    def update(self, measured_uv):
        if measured_uv > self.upper:
            self.current = max(self.floor, self.current - self.down)
        elif measured_uv < self.lower:
            self.current = min(self.ceiling, self.current + self.up)
        return self.current


# --- simulation ------------------------------------------------------------

def run(plant, controller, distances, noise_uv=NOISE_UV, seed=0):
    """One pulse per entry of `distances`. The controller sees a noisy ECAP
    and sets the current of the next pulse."""
    rng = np.random.default_rng(seed)
    current = controller.current
    out = {k: np.empty(len(distances)) for k in ("current", "ecap", "recruited")}
    for k, distance in enumerate(distances):
        ecap, fraction = plant.ecap(current, distance)
        out["current"][k], out["ecap"][k], out["recruited"][k] = current, ecap, fraction
        current = controller.update(ecap + rng.normal(0.0, noise_uv))
    return out


def summarize(trace, target_uv):
    ratio = trace["ecap"] / target_uv
    return dict(
        rms_error_pct=float(100 * np.sqrt(np.mean((ratio - 1) ** 2))),
        in_window_pct=float(100 * np.mean(np.abs(ratio - 1) <= WINDOW)),
        overstimulated_pct=float(100 * np.mean(ratio > OVER)),
        understimulated_pct=float(100 * np.mean(ratio < UNDER)),
        ecap_min_uv=float(trace["ecap"].min()), ecap_max_uv=float(trace["ecap"].max()),
        recruited_min_pct=float(100 * trace["recruited"].min()),
        recruited_max_pct=float(100 * trace["recruited"].max()),
        current_min_ma=float(trace["current"].min()), current_max_ma=float(trace["current"].max()),
    )


def growth_slope(plant, current_ma, distance_mm, half_width=0.5):
    """ECAP growth of the plant at an operating point [uV per mA]. A secant
    over +/-half_width, because the curve of a finite fiber sample has steps."""
    high = plant.ecap(current_ma + half_width, distance_mm)[0]
    low = plant.ecap(current_ma - half_width, distance_mm)[0]
    return (high - low) / (2 * half_width)


def growth_by_posture(plant, target_uv, distances_mm=(5.4, 5.0, 4.5, 4.0, 3.5, 3.0)):
    """How steeply the ECAP grows at the target, in each posture."""
    rows = []
    for d in distances_mm:
        current = plant.current_for(target_uv, d)
        slope = growth_slope(plant, current, d, half_width=0.1 * current)
        rows.append(dict(distance_mm=d, current_ma=current, slope_uv_per_ma=slope,
                         log_slope_uv=slope * current,
                         recruited_pct=100 * plant.ecap(current, d)[1]))
    return rows


def validate(plant, reference_path=HERE / "data" / "full_model_reference.json"):
    """The plant against full nerve_3D.py runs at the same operating points."""
    rows = []
    for ref in json.loads(reference_path.read_text()):
        ecap, fraction = plant.ecap(ref["current_ma"], ref["distance_mm"])
        rows.append(dict(ref, plant_fired=int(round(fraction * plant.n_fibers)), plant_ecap_uv=ecap,
                         ecap_error_pct=100 * (ecap / ref["ecap_uv"] - 1)))
    return rows


# --- figures ---------------------------------------------------------------

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
# fixed colors: proportional-step blue, fixed current orange, fixed-step aqua
COLORS = {"closed": "#257de0", "open": "#f47230", "fixed_step": "#00b894"}


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRID)
    ax.tick_params(colors=MUTED, length=0)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.xaxis.label.set_color(MUTED)
    ax.yaxis.label.set_color(MUTED)
    ax.title.set_color(INK)


def plot_scenario(t, distances, traces, target_uv, path, plt, posture_label="Lead-to-cord\ndistance (mm)",
                  discomfort_uv=None):
    """With `discomfort_uv` the ECAP and recruitment are drawn on log scales:
    on the calibrated simulator the fixed-current ECAP is 25 times the target."""
    fig, axes = plt.subplots(4, 1, figsize=(9, 8.6), sharex=True,
                             gridspec_kw=dict(height_ratios=[1, 1, 1.5, 1]))
    axes[0].plot(t, distances, color=MUTED, linewidth=1.5)
    axes[0].set_ylabel(posture_label)
    for when, label in ((11, "lies down"), (26, "gets up"), (35, "cough"), (50, "walking")):
        axes[0].annotate(label, (when, distances.max() + 0.25), ha="center", color=MUTED, fontsize=9)
    axes[0].set_ylim(distances.min() - 0.2, distances.max() + 0.7)

    for ax, key, scale in ((axes[1], "current", 1), (axes[2], "ecap", 1), (axes[3], "recruited", 100)):
        ax.plot(t, scale * traces["open"][key], color=COLORS["open"], linewidth=1.5, label="Fixed current")
        ax.plot(t, scale * traces["closed"][key], color=COLORS["closed"], linewidth=1.5, label="Closed loop")
    axes[1].set_ylabel("Stimulus\ncurrent (mA)")
    axes[2].axhspan(target_uv * (1 - WINDOW), target_uv * (1 + WINDOW), color=GRID, zorder=0)
    axes[2].axhline(target_uv, color=MUTED, linewidth=1, linestyle=(0, (4, 3)))
    axes[2].annotate("target ±20%", (t[0], target_uv * (1 - WINDOW)), xytext=(6, -12),
                     textcoords="offset points", ha="left", color=MUTED, fontsize=9)
    axes[2].set_ylabel("ECAP amplitude (µV)")
    axes[3].set_ylabel("Fibers\nrecruited (%)")
    axes[3].set_ylim(0, 105)
    if discomfort_uv:
        from matplotlib.ticker import FuncFormatter
        plain = FuncFormatter(lambda v, _: f"{v:g}")
        axes[2].axhline(discomfort_uv, color=INK, linewidth=1)
        axes[2].annotate("patients' median ECAP at discomfort", (t[0], discomfort_uv), xytext=(6, 4),
                         textcoords="offset points", ha="left", color=INK, fontsize=9)
        axes[2].set_yscale("log")
        axes[2].set_ylim(2, 1.6 * traces["open"]["ecap"].max())
        axes[2].set_ylabel("ECAP amplitude\n(µV, log scale)")
        axes[2].yaxis.set_major_formatter(plain)
        axes[3].set_yscale("log")
        axes[3].set_ylim(0.05, 100)
        axes[3].set_ylabel("Fibers recruited\n(%, log scale)")
        axes[3].yaxis.set_major_formatter(plain)
        for ax in axes[2:]:
            ax.minorticks_off()
    axes[3].set_xlabel("Time (s)")
    axes[3].set_xlim(t[0], t[-1])
    for ax in axes:
        _style(ax)
    axes[0].set_title("The same posture changes, with and without feedback", loc="left", fontsize=11)
    handles, labels = axes[1].get_legend_handles_labels()
    axes[0].legend(handles, labels, loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2,
                   frameon=False, fontsize=9, labelcolor=MUTED)
    fig.align_ylabels(axes)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_gain_sweep(gains, sweeps, open_error, path, plt):
    from matplotlib.ticker import FuncFormatter
    fig, ax = plt.subplots(figsize=(7.5, 4))
    labels = {"closed": "Proportional step", "fixed_step": "Fixed step"}
    for name, label in labels.items():
        ax.plot(gains, sweeps[name], color=COLORS[name], linewidth=2, label=label)
    ax.axhline(open_error, color=COLORS["open"], linewidth=2, label="Fixed current (no feedback)")
    ax.set_yscale("log")
    ax.axvline(DEFAULT_GAIN, color=MUTED, linewidth=1, linestyle=":")
    ax.annotate(f"gain used ({DEFAULT_GAIN:g})", (DEFAULT_GAIN, 0.42), xycoords=("data", "axes fraction"),
                xytext=(4, 0), textcoords="offset points", color=MUTED, fontsize=9)
    ax.set_xlabel("Loop gain at the baseline posture")
    ax.set_ylabel("RMS ECAP error (% of target, log scale)")
    ax.set_title("How hard the controller can push before it oscillates", loc="left", fontsize=11)
    ax.set_xlim(0, gains[-1])
    _style(ax)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: ""))
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, frameon=False,
              fontsize=9, labelcolor=MUTED)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


# --- uncertainty of the calibration, carried through the loop --------------

_ensemble = None
POSTERIOR_METRICS = ("rms_error_pct", "in_window_pct", "overstimulated_pct", "understimulated_pct",
                     "above_discomfort_pct")


def above_discomfort(trace):
    """Share of pulses whose ECAP is above the patients' median ECAP at
    discomfort [%]. Meaningful on the calibrated simulator only."""
    from control import calibrated
    return float(100 * np.mean(trace["ecap"] > calibrated.DISCOMFORT_UV))


def _with_discomfort(trace, target):
    return dict(summarize(trace, target), above_discomfort_pct=above_discomfort(trace))


def _draw_task(task):
    """The scenario on the simulator of one posterior draw: metrics of each
    controller. Every draw has its own postures, programmed current and loop
    slopes, found the same way as for the best fit."""
    global _ensemble
    from control import calibrated
    if _ensemble is None:
        _ensemble = calibrated.ensemble()
    k, fixed_step_gain = task
    plant = _ensemble[k]
    t = np.arange(0.0, DURATION_S, 1.0 / RATE_HZ)
    distances = csf_scenario(t, plant.baseline, plant.lying)
    programmed, target = calibrated.operating_point(plant, CALIBRATED_TARGET_FRACTION)
    slope = growth_slope(plant, programmed, plant.baseline, half_width=0.1 * programmed)
    max_ma = FEM_MAX_FACTOR * programmed
    controllers = dict(
        fixed_current=FixedCurrent(programmed),
        proportional_step=ProportionalStepController(target, slope * programmed, DEFAULT_GAIN, programmed, max_ma),
        fixed_step=FixedStepController(target, slope, fixed_step_gain, programmed, max_ma))
    return {name: _with_discomfort(run(plant, c, distances, noise_uv=CALIBRATED_NOISE_UV, seed=k), target)
            for name, c in controllers.items()}


def over_the_posterior(fixed_step_gain, workers=8):
    """Median and 90% interval of each controller's metrics over the
    posterior draws stored with the calibrated simulator."""
    from control import calibrated
    draws = len(calibrated.parameters()[1])
    with mp.get_context("spawn").Pool(workers) as pool:
        rows = pool.map(_draw_task, [(k, fixed_step_gain) for k in range(draws)], chunksize=4)
    out = dict(draws=draws)
    for name in rows[0]:
        out[name] = {}
        for metric in POSTERIOR_METRICS:
            low, mid, high = np.quantile([row[name][metric] for row in rows], [0.05, 0.5, 0.95])
            out[name][metric] = dict(median=float(mid), interval90=[float(low), float(high)])
    return out


# --- main ------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", choices=["uniform", "fem", "calibrated"], default="uniform",
                        help="simulator built on the uniform medium (default), on the finite-element fields, "
                             "or the one calibrated to patient recordings")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--plant", type=Path, help="simulator file, overriding --model's")
    parser.add_argument("--out", type=Path, help="output folder, overriding --model's")
    args = parser.parse_args()
    fem, tuned = args.model == "fem", args.model == "calibrated"
    if fem:
        from control import plant_fem
    out = args.out or (HERE / "results" / args.model if fem or tuned else HERE / "results")
    out.mkdir(parents=True, exist_ok=True)

    noise = NOISE_UV
    if tuned:
        from control import calibrated
        plant = calibrated.load(path=args.plant or calibrated.DATA_PATH)
    else:
        plant = EcapPlant(args.plant or (plant_fem.DATA_PATH if fem else DATA_PATH))
    t = np.arange(0.0, DURATION_S, 1.0 / RATE_HZ)
    baseline = plant.baseline
    if tuned:
        distances = csf_scenario(t, baseline, plant.lying)
        programmed, _ = calibrated.operating_point(plant, CALIBRATED_TARGET_FRACTION)
        max_ma, noise = FEM_MAX_FACTOR * programmed, CALIBRATED_NOISE_UV
        postures = tuple(float(d) for d in np.round(np.linspace(distances.max(), distances.min(), 6), 2))
        reference, label = HERE / "data" / "none.json", "Dorsal CSF\nthickness (mm)"
    elif fem:
        distances = csf_scenario(t, baseline)
        perception = float(np.quantile(plant.thresholds(baseline), 0.10, method="higher"))
        programmed = FEM_PROGRAMMED_FACTOR * perception
        max_ma = FEM_MAX_FACTOR * programmed
        postures = tuple(float(d) for d in np.round(np.linspace(distances.max(), distances.min(), 6), 2))
        reference, label = HERE / "data" / "full_model_reference_fem.json", "Dorsal CSF\nthickness (mm)"
    else:
        distances, programmed, max_ma = posture(t), PROGRAMMED_MA, MAX_MA
        postures = (5.4, 5.0, 4.5, 4.0, 3.5, 3.0)
        reference, label = HERE / "data" / "full_model_reference.json", "Lead-to-cord\ndistance (mm)"
    target = plant.ecap(programmed, baseline)[0]
    slope = growth_slope(plant, programmed, baseline, half_width=0.1 * programmed if fem or tuned else 0.5)
    go = lambda controller, noise_uv=noise: run(plant, controller, distances, noise_uv=noise_uv)
    log_slope = slope * programmed

    gains = np.round(np.arange(0.05, 2.0001, 0.05), 3)
    make = {"closed": lambda g: ProportionalStepController(target, log_slope, g, programmed, max_ma),
            "fixed_step": lambda g: FixedStepController(target, slope, g, programmed, max_ma)}
    sweeps = {name: np.array([summarize(go(factory(g)), target)["rms_error_pct"]
                              for g in gains]) for name, factory in make.items()}
    best = {name: float(gains[int(np.argmin(errors))]) for name, errors in sweeps.items()}

    traces = {
        "open": go(FixedCurrent(programmed)),
        "closed": go(make["closed"](DEFAULT_GAIN)),
        "fixed_step": go(make["fixed_step"](best["fixed_step"])),
    }
    open_error = summarize(traces["open"], target)["rms_error_pct"]

    metrics = dict(
        setup=dict(model=args.model, rate_hz=RATE_HZ, duration_s=DURATION_S, pulses=len(t),
                   programmed_ma=programmed, max_ma=max_ma, baseline_posture_mm=baseline,
                   posture_min_mm=float(distances.min()), posture_max_mm=float(distances.max()),
                   target_uv=target, noise_uv=noise, baseline_slope_uv_per_ma=slope,
                   baseline_log_slope_uv=log_slope,
                   baseline_recruited_pct=100 * plant.ecap(programmed, baseline)[1]),
        fixed_current=summarize(traces["open"], target),
        proportional_step=dict(summarize(traces["closed"], target), gain=DEFAULT_GAIN),
        fixed_step=dict(summarize(traces["fixed_step"], target), gain=best["fixed_step"]),
        gain_sweep=dict(
            gains=gains.tolist(),
            proportional_step_rms_error_pct=sweeps["closed"].tolist(),
            fixed_step_rms_error_pct=sweeps["fixed_step"].tolist(),
            best_gain=dict(proportional_step=best["closed"], fixed_step=best["fixed_step"])),
        growth_by_posture=growth_by_posture(plant, target, postures),
        plant_validation=validate(plant, reference) if reference.exists() else [],
    )
    if tuned:
        for name, key in (("fixed_current", "open"), ("proportional_step", "closed"), ("fixed_step", "fixed_step")):
            metrics[name]["above_discomfort_pct"] = above_discomfort(traces[key])
        metrics["setup"].update(
            discomfort_uv=calibrated.DISCOMFORT_UV, lying_posture_mm=plant.lying, pulse_width_ms=plant.pulse_width, fibers=plant.fibers,
            steepness_per_um=plant.steepness, target_fraction_of_discomfort_ecap=CALIBRATED_TARGET_FRACTION)
        coarse = gains[1::4]
        metrics["noise_sweep"] = [dict(
            noise_uv=n,
            fixed_current_rms_error_pct=summarize(go(FixedCurrent(programmed), n), target)["rms_error_pct"],
            proportional_step_rms_error_pct=summarize(go(make["closed"](DEFAULT_GAIN), n), target)["rms_error_pct"],
            proportional_step_best_gain=float(coarse[int(np.argmin(
                [summarize(go(make["closed"](g), n), target)["rms_error_pct"] for g in coarse]))]))
            for n in CALIBRATED_NOISE_SWEEP_UV]
        metrics["posterior"] = over_the_posterior(best["fixed_step"], args.workers)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plot_scenario(t, distances, traces, target, out / "closed_loop.png", plt, label,
                  discomfort_uv=calibrated.DISCOMFORT_UV if tuned else None)
    plot_gain_sweep(gains, sweeps, open_error, out / "gain_sweep.png", plt)

    for name in ("fixed_current", "fixed_step", "proportional_step"):
        m = metrics[name]
        print(f"{name:18s} RMS error {m['rms_error_pct']:6.1f} %   in window {m['in_window_pct']:5.1f} %   "
              f"over {m['overstimulated_pct']:5.1f} %   under {m['understimulated_pct']:5.1f} %   "
              f"recruited {m['recruited_min_pct']:.0f}-{m['recruited_max_pct']:.0f} %   gain {m.get('gain', '-')}")
    print("best gains:", best)
    for row in metrics["growth_by_posture"]:
        print("  ", {k: round(v, 2) for k, v in row.items()})
    for r in metrics["plant_validation"]:
        print(f"   {r['posture']:4s} {r['current_ma']:4.1f} mA: fired {r['plant_fired']} vs {r['fired']}, "
              f"ECAP {r['plant_ecap_uv']:.1f} vs {r['ecap_uv']:.1f} uV ({r['ecap_error_pct']:+.1f} %)")


if __name__ == "__main__":
    main()
