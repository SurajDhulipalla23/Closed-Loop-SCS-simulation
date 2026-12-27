"""Render the overview video of this repository from its stored results.

    python docs/video/make_video.py                    # collect the data, draw every frame, encode the MP4 and the GIF
    python docs/video/make_video.py --check 3 12.5 40  # only the frames at these times [s], as PNG

Every chart is drawn from files the repository already holds: the canal
geometry of the finite-element model, the calibrated simulator, the
calibration and inference results, the surrogate's held-out cases and the
agent benchmark. Nothing is simulated in NEURON here. Needs ffmpeg.
"""
import argparse
import json
import pickle
import subprocess
import sys
import tempfile
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

FPS = 30
SIZE_IN, DPI = (16, 9), 120                      # 1920 x 1080
BLUE, ORANGE, GREEN, INK, MUTED, GRID = "#257de0", "#f47230", "#12996f", "#191919", "#666666", "#e6e6e6"
BONE, EPIDURAL, DURA, CSF, WHITE_MATTER, GRAY_MATTER = "#e2ded6", "#f4f0e8", "#b5ae9f", "#d6e7fb", "#fcfbf8", "#d2cdc3"
UNLIT, LIT = "#d3d8df", "#0b3f94"
FIBERS = (("sweeney", "Sweeney fiber", BLUE), ("mrg", "MRG fiber", ORANGE),
          ("mrg_sensory", "MRG fiber, sensory variant", GREEN))


# --- data ---------------------------------------------------------------------

def prepare(path):
    """Everything the scenes draw, read or computed once from the repository."""
    from dataclasses import asdict

    import fiber_models
    from control import calibrated, simulate as sim
    from fem import fields as fem_fields
    from fem.geometry import Canal, dorsal_half_sites
    from mrg import surrogate as mrg_surrogate
    from surrogate import train

    load = lambda p: json.loads((ROOT / p).read_text())
    out = {}

    canal = Canal()
    out["canal"] = dict({k: v for k, v in asdict(canal).items() if isinstance(v, float)},
                        lead_y=canal.lead_y, sites=np.array(dorsal_half_sites()))

    # the calibrated simulator, and which fibers fire where
    plant = calibrated.load()
    site = plant.site.astype(int)
    per_site = np.bincount(site, weights=plant.weights)

    def lit(current, csf):
        share = plant.recruited(current, csf) * plant.weights
        return np.bincount(site, weights=share, minlength=len(per_site)) / per_site

    programmed, _ = calibrated.operating_point(plant, sim.CALIBRATED_TARGET_FRACTION)
    target = plant.ecap(programmed, plant.baseline)[0]
    out["setup"] = dict(programmed=programmed, target=target, seated=plant.baseline, lying=plant.lying,
                        discomfort=calibrated.DISCOMFORT_UV, window=sim.WINDOW)

    # one current, the cord moving from seated to lying
    path_csf = np.linspace(plant.baseline, plant.lying, 61)
    out["problem"] = dict(
        csf=path_csf, t_ms=plant.t,
        waves=np.array([plant.waveform(programmed, c)[0] for c in path_csf]),
        ecap=np.array([plant.ecap(programmed, c)[0] for c in path_csf]),
        lit=np.array([lit(programmed, c) for c in path_csf]))

    # field, recruitment and growth curve in the two postures
    field = fem_fields.load()
    z = np.linspace(-25, 25, 301)
    currents = np.linspace(0.0, 8.0, 161)
    curves = {name: np.array([plant.ecap(i, c) for i in currents])
              for name, c in (("seated", plant.baseline), ("lying", plant.lying))}
    out["model"] = dict(
        z=z, potential={name: field.potential(z, 0, c) for name, c in (("seated", plant.baseline), ("lying", plant.lying))},
        currents=currents, ecap={k: v[:, 0] for k, v in curves.items()},
        recruited={k: 100 * v[:, 1] for k, v in curves.items()})

    # the posture scenario with and without feedback
    t = np.arange(0.0, sim.DURATION_S, 1.0 / sim.RATE_HZ)
    csf = sim.csf_scenario(t, plant.baseline, plant.lying)
    slope = sim.growth_slope(plant, programmed, plant.baseline, half_width=0.1 * programmed)
    controllers = {
        "open": sim.FixedCurrent(programmed),
        "closed": sim.ProportionalStepController(target, slope * programmed, sim.DEFAULT_GAIN, programmed,
                                                 sim.FEM_MAX_FACTOR * programmed)}
    traces = {k: sim.run(plant, c, csf, noise_uv=sim.CALIBRATED_NOISE_UV) for k, c in controllers.items()}
    stored = load("control/results/calibrated/metrics.json")
    for key, name in (("open", "fixed_current"), ("closed", "proportional_step")):
        assert abs(sim.above_discomfort(traces[key]) - stored[name]["above_discomfort_pct"]) < 1e-6, key
        traces[key]["lit"] = np.array([lit(i, c) for i, c in zip(traces[key]["current"], csf)], dtype=np.float32)
    out["loop"] = dict(t=t, csf=csf, traces=traces, posterior=stored.get("posterior"))

    # the surrogate on fibers it never saw
    population = train.load(mrg_surrogate.POPULATION_DATA_PATHS["mrg_sensory"])
    unseen = train.subset(population, population["split"] == "population_test")
    predicted, _ = train.load_ensemble(fiber_models.get("mrg_sensory").population_path).predict(unseen)
    errors = train.percent_error(predicted, unseen["log_thr"])
    out["surrogate"] = dict(true=10 ** unseen["log_thr"], predicted=10 ** predicted, median_pct=float(np.median(errors)),
                            largest_pct=float(errors.max()), fibers=int(len(np.unique(unseen["fiber_index"]))))
    stored = load("mrg/results/surrogate_population_sensory.json")["sets"]["population"]["with_population_cases"]
    assert abs(out["surrogate"]["median_pct"] - stored["median_pct"]) < 1e-3

    # calibration
    out["calibration"] = {}
    for model, _, _ in FIBERS:
        result = load(f"validation/results/calibration_{model}.json")
        grid = np.array(result["parameters"]["csf_seated_mm"]["grid"])
        joint = np.array(result["joint_csf"])                    # [seated, lying]
        change = np.round(grid[:, None] - grid[None, :], 2)
        steps = np.unique(change[change > 0])
        out["calibration"][model] = dict(
            grid=grid, joint=joint, steps=steps, marginal=np.array([joint[change == s].sum() for s in steps]),
            change=result["parameters"]["csf_change_mm"], chronaxie=result["predictions"]["chronaxie_us"],
            worst_fit=max(abs(v["z_best"]) for v in result["fit"].values()))
    out["patients"] = load("validation/data/brucker_hahn_2023.json")

    # inference
    result = load("validation/results/inference_mrg_sensory.json")
    out["inference"] = dict(
        quantiles=np.linspace(0.005, 0.995, 100), marginals=result["marginals"], levels=np.array(result["levels"]),
        coverage=result["coverage"]["network"], simulations=result["simulations"],
        synthetic_patients=result["synthetic_patients"], learning_curve=result["learning_curve"],
        posterior=result["posterior"])

    # agent benchmark
    result = load("scs_mcp/results/benchmark.json")
    out["benchmark"] = dict(
        model=result["model"], summary=result["summary"], kinds=[r["kind"] for r in result["rows"]],
        correct={arm: [bool(r[arm]["correct"]) for r in result["rows"]] for arm in ("with_tools", "without_tools")})

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pickle.dumps(out))
    return out


# --- drawing helpers ----------------------------------------------------------

def smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def ramp(t, start, duration=0.5):
    return float(smooth((t - start) / duration))


def say(fig, x, y, text, t, at=0.0, size=20, color=INK, weight="normal", ha="left", va="top", rise=0.012, **kw):
    """Text that fades in at `at` seconds, rising slightly."""
    a = ramp(t, at)
    if a <= 0:
        return None
    return fig.text(x, y - rise * (1 - a), text, fontsize=size, color=color, fontweight=weight, ha=ha, va=va,
                    alpha=a, linespacing=1.35, zorder=60, **kw)


def veil(fig, rect, a, pad=(0.055, 0.07, 0.02, 0.03)):
    """Fade an axes in: a white sheet over it, thinning as `a` goes to 1."""
    from matplotlib.patches import Rectangle
    if a >= 1:
        return
    left, bottom, width, height = rect
    fig.add_artist(Rectangle((left - pad[0], bottom - pad[1]), width + pad[0] + pad[2], height + pad[1] + pad[3],
                             transform=fig.transFigure, facecolor="white", edgecolor="none", alpha=1 - a, zorder=50))


def swatch(fig, x, y, color, t, at, length=0.022):
    from matplotlib.lines import Line2D
    a = ramp(t, at)
    if a > 0:
        fig.add_artist(Line2D([x, x + length], [y, y], transform=fig.transFigure, color=color, linewidth=5,
                              solid_capstyle="round", alpha=a, zorder=60))


def axes(fig, rect, xlabel=None, ylabel=None, grid=True):
    ax = fig.add_axes(rect)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#cccccc")
    ax.tick_params(colors=MUTED, length=0, labelsize=14, pad=6)
    if grid:
        ax.grid(True, color=GRID, linewidth=1)
        ax.set_axisbelow(True)
    if xlabel:
        ax.set_xlabel(xlabel, color=MUTED, fontsize=15, labelpad=8)
    if ylabel:
        ax.set_ylabel(ylabel, color=MUTED, fontsize=15, labelpad=8)
    return ax


def reveal(x, y, fraction):
    """The first `fraction` of a line."""
    n = int(round(np.clip(fraction, 0, 1) * len(x)))
    return x[:n], y[:n]


def chrome(fig, t, kicker, headline):
    say(fig, 0.05, 0.945, kicker.upper(), t, 0.05, size=14, color=MUTED, weight="bold")
    say(fig, 0.05, 0.905, headline, t, 0.2, size=27, weight="bold")


def lit_colors(values):
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("lit", [UNLIT, LIT])(np.sqrt(np.clip(values, 0, 1)))


def draw_canal(fig, rect, canal, dcsf, lit, labels=0.0, dimension=True, dot=30, font=15, view=11.7, centre=0.0):
    """Cross-section of the spinal canal at this dorsal CSF thickness, with
    the fiber sites shaded by the share of their fibers that fire."""
    from matplotlib.patches import Circle, Ellipse
    ax = fig.add_axes(rect)
    ax.set_xlim(-view, view)
    ax.set_ylim(centre - view, centre + view)
    ax.set_aspect("equal")
    ax.axis("off")
    cord_y = canal["sac_radius"] - dcsf - canal["cord_half_depth"]
    top = cord_y + canal["cord_half_depth"]
    lead_y = canal["lead_y"]
    ax.add_patch(Circle((0, centre), view - 0.1, facecolor=BONE, edgecolor="none"))
    ax.add_patch(Circle((0, 0), canal["canal_radius"], facecolor=EPIDURAL, edgecolor="none"))
    ax.add_patch(Circle((0, 0), canal["sac_radius"] + canal["dura"], facecolor=DURA, edgecolor="none"))
    ax.add_patch(Circle((0, 0), canal["sac_radius"], facecolor=CSF, edgecolor="none"))
    ax.add_patch(Ellipse((0, cord_y), 2 * canal["cord_half_width"], 2 * canal["cord_half_depth"],
                         facecolor=WHITE_MATTER, edgecolor="#b9b3a6", linewidth=1.2))
    for x, y, a, b in ((-1.6, cord_y - 0.2, 0.55, 2.3), (1.6, cord_y - 0.2, 0.55, 2.3), (0.0, cord_y - 0.2, 1.3, 0.45)):
        ax.add_patch(Ellipse((x, y), 2 * a, 2 * b, facecolor=GRAY_MATTER, edgecolor="none"))
    ax.add_patch(Circle((0, lead_y), canal["lead_radius"] + canal["encapsulation"], facecolor="#9a958b", edgecolor="none"))
    ax.add_patch(Circle((0, lead_y), canal["lead_radius"], facecolor=INK, edgecolor="none"))

    sx, depth = canal["sites"].T
    sy = cord_y + canal["cord_half_depth"] * np.sqrt(1 - (sx / canal["cord_half_width"]) ** 2) - depth
    colors = lit_colors(np.concatenate([lit, lit]))
    ax.scatter(np.concatenate([sx, -sx]), np.concatenate([sy, sy]), s=dot, c=colors, edgecolors="none", zorder=5)
    crop = Circle((0, centre), view - 0.1, transform=ax.transData)
    for artist in ax.patches:
        artist.set_clip_path(crop)

    if dimension:
        ax.annotate("", (0, canal["sac_radius"] - 0.05), (0, top + 0.05),
                    arrowprops=dict(arrowstyle="<->", color=INK, linewidth=1.6, shrinkA=0, shrinkB=0))
        ax.text(0.55, (top + canal["sac_radius"]) / 2, f"{dcsf:.1f} mm", color=INK, fontsize=font, fontweight="bold",
                va="center", ha="left")
    if labels > 0:
        for text, target, y in (("stimulation lead", (0.75, lead_y), 9.3), ("sensory fibers", (1.3, top - 0.9), 5.0),
                                ("spinal cord", (3.9, cord_y - 1.2), 0.5), ("fluid (CSF)", (4.5, -4.2), -4.0)):
            ax.annotate(text, target, (12.6, y), color=INK, fontsize=font, va="center", ha="left", alpha=labels,
                        annotation_clip=False,
                        arrowprops=dict(arrowstyle="-", color=MUTED, linewidth=1, alpha=labels, shrinkA=4, shrinkB=2))
    return ax


# --- scenes -------------------------------------------------------------------

def scene_title(fig, t, D):
    say(fig, 0.08, 0.70, "Closed-loop spinal cord stimulation", t, 0.2, size=46, weight="bold")
    say(fig, 0.08, 0.585, "A model of the nerve signal, calibrated to patient recordings,\n"
                          "with its neural surrogates and a controller", t, 0.7, size=25, color=MUTED)
    ax = fig.add_axes([0.08, 0.14, 0.84, 0.26])
    ax.axis("off")
    p = D["problem"]
    ax.plot(*reveal(p["t_ms"], p["waves"][-1], (t - 1.0) / 2.2), color=BLUE, linewidth=3.5, solid_capstyle="round")
    ax.set_xlim(p["t_ms"][0], p["t_ms"][-1])
    ax.set_ylim(p["waves"][-1].min() * 1.15, p["waves"][-1].max() * 1.15)
    say(fig, 0.08, 0.095, "Every chart in this video is drawn from the repository's stored results.", t, 2.6,
        size=15, color=MUTED)


def scene_problem(fig, t, D):
    chrome(fig, t, "The problem", "The cord moves with posture, and the same pulse\ngives a very different response")
    p, setup = D["problem"], D["setup"]
    move = float(smooth((t - 4.6) / 3.4))
    k = int(round(move * (len(p["csf"]) - 1)))
    dcsf = p["csf"][k]
    draw_canal(fig, [0.035, 0.115, 0.36, 0.64], D["canal"], dcsf, p["lit"][k], labels=ramp(t, 1.0, 0.8))
    say(fig, 0.215, 0.105, "Seated" if move < 0.5 else "Lying down", t, 0.8, size=20, weight="bold", ha="center")
    say(fig, 0.215, 0.068, "darker dots: more of the fibers there fire", t, 4.6, size=14, color=MUTED, ha="center")

    rect = [0.645, 0.475, 0.30, 0.215]
    a = ramp(t, 2.4)
    if a > 0:
        ax = axes(fig, rect, xlabel="Time after the pulse (ms)", ylabel="µV")
        ax.plot(p["t_ms"], p["waves"][0], color=MUTED, linewidth=2.5)
        ax.text(3.75, 14, "seated", color=INK, fontsize=13, ha="right", va="bottom")
        if k > 0:
            ax.plot(p["t_ms"], p["waves"][k], color=BLUE, linewidth=3)
            ax.text(2.82, 0.96 * p["waves"][-1].max(), "lying down" if move >= 1 else "moving", color=INK, fontsize=13,
                    ha="left", va="top")
        ax.set_xlim(p["t_ms"][0], p["t_ms"][-1])
        ax.set_ylim(p["waves"][-1].min() * 1.15, p["waves"][-1].max() * 1.15)
        veil(fig, rect, a)
    say(fig, 0.645, 0.755, "The recorded response (ECAP)", t, 2.4, size=18, weight="bold")
    say(fig, 0.645, 0.365, "ECAP amplitude", t, 2.8, size=15, color=MUTED)
    say(fig, 0.645, 0.335, f"{p['ecap'][k]:.0f} µV", t, 2.8, size=40, weight="bold")
    say(fig, 0.80, 0.322, f"patients' median at\ndiscomfort: {setup['discomfort']:g} µV", t, 3.4, size=15, color=MUTED)
    say(fig, 0.645, 0.215, "Lying down brings the cord\nabout 2 mm closer to the lead.", t, 8.3, size=18)
    say(fig, 0.645, 0.125, f"Same current, a response\n{p['ecap'][-1] / p['ecap'][0]:.0f} times larger.", t, 9.3,
        size=18, weight="bold")


def scene_model(fig, t, D):
    chrome(fig, t, "The model", "From the electric field to the signal the stimulator records")
    m = D["model"]
    panels = (
        ("1  Electric field", "potential along one fiber", "0.1% median error against\nexact solutions",
         m["z"], m["potential"], "Position along the cord (mm)", "mV per mA", None),
        ("2  Nerve fibers", "share of fibers that fire", "three fiber models in NEURON:\nSweeney, MRG, MRG sensory",
         m["currents"], m["recruited"], "Stimulus current (mA)", "%", None),
        ("3  Recorded signal", "ECAP amplitude", "what a closed-loop stimulator\nmeasures after every pulse",
         m["currents"], m["ecap"], "Stimulus current (mA)", "µV", 120.0))
    for j, (title, sub, note, x, ys, xlabel, unit, top) in enumerate(panels):
        at = 0.6 + 2.3 * j
        left = 0.075 + 0.315 * j
        rect = [left, 0.335, 0.235, 0.30]
        say(fig, left, 0.76, title, t, at, size=22, weight="bold")
        say(fig, left, 0.712, f"{sub} ({unit})", t, at, size=15, color=MUTED)
        a = ramp(t, at)
        if a > 0:
            ax = axes(fig, rect, xlabel=xlabel)
            grow = (t - at - 0.3) / 1.3
            for name, color, label in (("seated", MUTED, "seated"), ("lying", BLUE, "lying down")):
                y = ys[name] if top is None else np.where(ys[name] <= top, ys[name], np.nan)
                ax.plot(*reveal(x, y, grow), color=color, linewidth=3, solid_capstyle="round")
            ax.set_xlim(x[0], x[-1])
            high = top if top else 1.08 * max(np.nanmax(v) for v in ys.values())
            ax.set_ylim(0, high)
            if grow > 1:
                b = ramp(t, at + 1.6)
                where = {0: ((0.62, 0.86), (0.62, 0.30)), 1: ((0.34, 0.78), (0.70, 0.30)), 2: ((0.20, 0.78), (0.72, 0.42))}[j]
                ax.text(*where[0], "lying down", color=INK, fontsize=14, transform=ax.transAxes, alpha=b,
                        bbox=dict(facecolor="white", edgecolor="none", pad=2, alpha=0.85 * b))
                ax.text(*where[1], "seated", color=INK, fontsize=14, transform=ax.transAxes, alpha=b,
                        bbox=dict(facecolor="white", edgecolor="none", pad=2, alpha=0.85 * b))
            veil(fig, rect, a)
        say(fig, left, 0.215, note, t, at + 1.2, size=15, color=MUTED)
        if j < 2:
            say(fig, left + 0.262, 0.52, "→", t, at + 2.0, size=30, color=MUTED, ha="center")
    swatch(fig, 0.075, 0.105, MUTED, t, 2.2)
    say(fig, 0.105, 0.118, "seated", t, 2.2, size=15)
    swatch(fig, 0.19, 0.105, BLUE, t, 2.2)
    say(fig, 0.22, 0.118, "lying down: the cord is closer to the lead", t, 2.2, size=15)


def scene_surrogate(fig, t, D):
    chrome(fig, t, "Neural surrogates", "A network replaces NEURON, and makes the calibration possible")
    s = D["surrogate"]
    rect = [0.075, 0.175, 0.30, 0.50]
    a = ramp(t, 0.6)
    if a > 0:
        ax = axes(fig, rect, xlabel="NEURON threshold (mA)", ylabel="Network threshold (mA)")
        order = np.random.default_rng(0).permutation(len(s["true"]))
        n = int(len(order) * np.clip((t - 1.0) / 2.6, 0, 1))
        low, high = 0.8 * s["true"].min(), 1.25 * s["true"].max()
        ax.plot([low, high], [low, high], color=MUTED, linewidth=1.2)
        ax.scatter(s["true"][order[:n]], s["predicted"][order[:n]], s=34, color=BLUE, edgecolors="white", linewidths=0.8,
                   zorder=3)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(low, high)
        ax.set_ylim(low, high)
        from matplotlib.ticker import FuncFormatter, NullFormatter
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            axis.set_minor_formatter(NullFormatter())
        veil(fig, rect, a)
    say(fig, 0.075, 0.76, f"On {s['fibers']} fibers it never saw", t, 0.6, size=18, weight="bold")
    say(fig, 0.075, 0.722, f"{len(s['true'])} thresholds, NEURON against the network", t, 0.6, size=14, color=MUTED)
    say(fig, 0.105, 0.655, f"{s['median_pct']:.2f}%", t, 3.8, size=40, weight="bold")
    say(fig, 0.105, 0.578, "median error", t, 3.8, size=16, color=MUTED)

    # the time the calibration takes, to scale
    left, width = 0.47, 0.47
    say(fig, left, 0.76, "1.6 million thresholds for each fiber model", t, 5.0, size=18, weight="bold")
    grow = float(smooth((t - 5.8) / 1.8))
    if grow > 0:
        from matplotlib.patches import Rectangle
        solid = width * 110 / 140 * grow
        fig.add_artist(Rectangle((left, 0.60), solid, 0.045, transform=fig.transFigure, facecolor=ORANGE, edgecolor="none"))
        fig.add_artist(Rectangle((left + solid, 0.60), width * 30 / 140 * grow, 0.045, transform=fig.transFigure,
                                 facecolor=ORANGE, edgecolor="none", alpha=0.45))
    b = ramp(t, 7.8)
    if b > 0:
        from matplotlib.lines import Line2D
        fig.add_artist(Line2D([left, left], [0.455, 0.50], transform=fig.transFigure, color=BLUE, linewidth=2.5, alpha=b))
    say(fig, left, 0.70, "NEURON", t, 5.4, size=17, weight="bold")
    say(fig, left + 0.085, 0.70, "110 to 140 days", t, 6.6, size=17)
    say(fig, left, 0.555, "Surrogate", t, 7.8, size=17, weight="bold")
    say(fig, left + 0.105, 0.555, "13 to 26 minutes", t, 7.8, size=17)
    say(fig, left + 0.012, 0.492, "drawn to the same scale, this bar is thinner than a pixel", t, 8.4, size=15, color=MUTED)
    say(fig, left, 0.385, "Trained on 4,000 to 7,000 NEURON thresholds.", t, 9.0, size=17)
    say(fig, left, 0.325, "A check in NEURON caught a network that was within 1%\n"
                          "on thresholds yet moved a headline number by 90 µs.\n"
                          "1,500 more simulations fixed it.", t, 10.2, size=17, color=MUTED)


def scene_calibration(fig, t, D):
    from matplotlib.colors import LinearSegmentedColormap
    chrome(fig, t, "Calibration to patients", "Whichever fiber model is used, the recordings say\nthe cord moves about 2 mm")
    c = D["calibration"]
    sensory = c["mrg_sensory"]
    rect = [0.075, 0.165, 0.285, 0.507]
    a = ramp(t, 0.6)
    if a > 0:
        ax = axes(fig, rect, xlabel="Fluid layer, seated (mm)", ylabel="Fluid layer, lying down (mm)", grid=False)
        grid = sensory["grid"]
        edge = (grid[0] - 0.05, grid[-1] + 0.05)
        xlim, ylim = (edge[1] - 2.15, edge[1]), (edge[0], edge[0] + 2.15)
        shown = sensory["joint"].T * float(smooth((t - 1.0) / 1.5))
        ax.imshow(shown, origin="lower", extent=(*edge, *edge), vmin=0, vmax=sensory["joint"].max(),
                  cmap=LinearSegmentedColormap.from_list("fit", ["#ffffff", "#a9cdf5", BLUE]), interpolation="nearest")
        b = ramp(t, 2.8)
        for shift, color, width in ((1, MUTED, 1), (2, INK, 1.8), (3, MUTED, 1)):
            ax.plot([xlim[0], xlim[1]], [xlim[0] - shift, xlim[1] - shift], color=color, linewidth=width,
                    linestyle=(0, (5, 4)), alpha=b)
            weight = "bold" if shift == 2 else "normal"
            if xlim[1] - shift > ylim[1]:            # the line leaves through the top
                ax.text(ylim[1] + shift - 0.12, ylim[1] - 0.05, f"{shift} mm closer", color=color, fontsize=13, ha="right",
                        va="top", alpha=b, fontweight=weight)
            else:
                ax.text(xlim[1] + 0.05, xlim[1] - shift, f"{shift} mm closer", color=color, fontsize=13, ha="left",
                        va="center", alpha=b, fontweight=weight)
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_xticks([3.0, 3.5, 4.0, 4.5, 5.0])
        ax.set_yticks([1.5, 2.0, 2.5, 3.0, 3.5])
        veil(fig, rect, a)
    say(fig, 0.075, 0.745, "Which fluid thicknesses fit the recordings", t, 0.6, size=18, weight="bold")
    say(fig, 0.075, 0.708, "sensory fiber; darker = more probable", t, 0.6, size=14, color=MUTED)

    rect = [0.50, 0.36, 0.44, 0.30]
    a = ramp(t, 4.0)
    if a > 0:
        ax = axes(fig, rect, xlabel="How far the cord moves on lying down (mm)")
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.grid(False)
        for j, (model, name, color) in enumerate(FIBERS):
            b = ramp(t, 4.4 + 0.9 * j)
            ax.plot(c[model]["steps"], c[model]["marginal"] * b, color=color, linewidth=3, solid_capstyle="round")
        ax.set_xlim(0.9, 3.3)
        ax.set_ylim(0, 1.12 * max(c[m]["marginal"].max() for m, _, _ in FIBERS))
        veil(fig, rect, a)
    say(fig, 0.50, 0.745, "The cord's movement, from each fiber model", t, 4.0, size=18, weight="bold")
    for j, (model, name, color) in enumerate(FIBERS):
        at = 4.4 + 0.9 * j
        change = c[model]["change"]
        swatch(fig, 0.50, 0.234 - 0.045 * j, color, t, at)
        say(fig, 0.532, 0.247 - 0.045 * j, f"{name}:  {change['median']:.1f} mm  ({change['low']:.1f} to {change['high']:.1f})",
            t, at, size=16)
    say(fig, 0.075, 0.085, "Four numbers from patients (Brucker-Hahn et al. 2023), five unknowns, 1.4 million combinations scored "
                           "for each fiber model.", t, 8.4, size=15, color=MUTED)


def scene_inference(fig, t, D):
    chrome(fig, t, "Neural posterior estimation", "A flow-matching network reaches the same answer,\nand its intervals hold what they claim")
    inf = D["inference"]
    rect = [0.075, 0.26, 0.36, 0.41]
    a = ramp(t, 0.6)
    if a > 0:
        ax = axes(fig, rect, xlabel="How far the cord moves on lying down (mm)", ylabel="Cumulative probability")
        row = inf["marginals"]["csf_change_mm"]
        ax.plot(*reveal(np.array(row["importance_sampling"]), inf["quantiles"], (t - 1.0) / 1.2), color="#b9b9b9",
                linewidth=8, solid_capstyle="round")
        ax.plot(*reveal(np.array(row["network"]), inf["quantiles"], (t - 2.2) / 1.2), color=BLUE, linewidth=2.5)
        ax.set_xlim(1.5, 2.6)
        ax.set_ylim(0, 1)
        veil(fig, rect, a)
    say(fig, 0.075, 0.745, "One posterior, two ways", t, 0.6, size=18, weight="bold")
    swatch(fig, 0.075, 0.133, "#b9b9b9", t, 1.0)
    say(fig, 0.106, 0.146, "exact: 20 million weighted draws", t, 1.0, size=15)
    swatch(fig, 0.075, 0.093, BLUE, t, 2.2)
    say(fig, 0.106, 0.106, "network: trained on simulated patients", t, 2.2, size=15)

    rect = [0.58, 0.26, 0.235, 0.41]
    a = ramp(t, 3.8)
    if a > 0:
        ax = axes(fig, rect, xlabel="Interval claims to hold (%)", ylabel="Holds the truth (%)")
        ax.plot([0, 100], [0, 100], color=INK, linewidth=1.3, linestyle=(0, (5, 4)))
        for values in inf["coverage"].values():
            ax.plot(*reveal(100 * inf["levels"], 100 * np.array(values), (t - 4.3) / 1.4), color=BLUE, linewidth=2.2,
                    marker="o", markersize=5, alpha=0.8)
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 100)
        ax.set_aspect("equal")
        veil(fig, rect, a)
    say(fig, 0.58, 0.745, f"Checked on {inf['synthetic_patients']:,} synthetic patients", t, 3.8, size=18, weight="bold")
    say(fig, 0.58, 0.708, "one line per unknown; the dashed line is perfect", t, 3.8, size=14, color=MUTED)
    say(fig, 0.58, 0.146, "It needs 30,000 simulations to get there:\nno saving at five unknowns, and the\nrepository says so.",
        t, 6.2, size=15, color=MUTED)


def scene_loop(fig, t, D):
    from matplotlib.ticker import FuncFormatter, NullFormatter
    chrome(fig, t, "Closed loop", "With feedback, the response stays below the discomfort level")
    loop, setup = D["loop"], D["setup"]
    time, csf, traces = loop["t"], loop["csf"], loop["traces"]
    played = float(np.clip((t - 1.2) / 13.8, 0, 1))
    k = int(round(played * (len(time) - 1)))
    for j, (key, name, color) in enumerate((("open", "Fixed current", ORANGE), ("closed", "With feedback", BLUE))):
        bottom = 0.46 - 0.335 * j
        above = 100 * np.mean(traces[key]["ecap"][:k + 1] > setup["discomfort"])
        draw_canal(fig, [0.035, bottom, 0.175, 0.311], D["canal"], csf[k], traces[key]["lit"][k], dimension=False, dot=17,
                   view=9.4, centre=0.7)
        swatch(fig, 0.05, bottom + 0.322, color, t, 0.4)
        say(fig, 0.08, bottom + 0.336, name, t, 0.4, size=17, weight="bold")
        for offset, label, value in ((0.275, "current", f"{traces[key]['current'][k]:.1f} mA"),
                                     (0.185, "ECAP", f"{traces[key]['ecap'][k]:.0f} µV"),
                                     (0.095, "above discomfort so far", f"{above:.1f}% of pulses")):
            say(fig, 0.222, bottom + offset, label, t, 0.6, size=13, color=MUTED)
            say(fig, 0.222, bottom + offset - 0.027, value, t, 0.6, size=19, weight="bold")

    seconds = FuncFormatter(lambda v, _: f"{v:g} s")
    left, width = 0.435, 0.52
    ax = axes(fig, [left, 0.665, width, 0.095])
    ax.plot(time[:k + 1], csf[:k + 1], color=MUTED, linewidth=2.2)
    ax.plot(time[k], csf[k], "o", color=MUTED, markersize=8, markeredgecolor="white", markeredgewidth=1.5)
    for when, label in ((11, "lies down"), (26, "gets up"), (35, "cough"), (50, "walking")):
        if time[k] >= when - 1:
            ax.text(when, csf.max() + 0.35, label, color=INK, fontsize=13, ha="center", va="bottom")
    ax.set_ylim(csf.min() - 0.3, csf.max() + 1.3)
    ax.set_ylabel("Fluid layer\n(mm)", color=MUTED, fontsize=13)
    ax.set_xticklabels([])

    ax2 = axes(fig, [left, 0.50, width, 0.125])
    ax3 = axes(fig, [left, 0.165, width, 0.295])
    for key, color in (("open", ORANGE), ("closed", BLUE)):
        for target, name in ((ax2, "current"), (ax3, "ecap")):
            target.plot(time[:k + 1], traces[key][name][:k + 1], color=color, linewidth=2)
            target.plot(time[k], traces[key][name][k], "o", color=color, markersize=8, markeredgecolor="white",
                        markeredgewidth=1.5, zorder=4)
    ax2.set_ylim(0.8, 6.3)
    ax2.set_ylabel("Current\n(mA)", color=MUTED, fontsize=13)
    ax2.set_xticklabels([])
    goal = setup["target"]
    ax3.axhspan(goal * (1 - setup["window"]), goal * (1 + setup["window"]), color=GRID, zorder=0)
    ax3.axhline(setup["discomfort"], color=INK, linewidth=1.5)
    box = dict(facecolor="white", edgecolor="none", pad=1.5, alpha=0.85)
    ax3.text(0.6, setup["discomfort"] * 1.09, "patients' median ECAP at discomfort", color=INK, fontsize=13, va="bottom",
             bbox=box, zorder=6)
    ax3.text(0.6, goal * 0.60, "target ±20%", color=MUTED, fontsize=13, va="top", bbox=box, zorder=6)
    ax3.set_yscale("log")
    ax3.set_ylim(2, 480)
    ax3.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax3.yaxis.set_minor_formatter(NullFormatter())
    ax3.minorticks_off()
    ax3.set_ylabel("ECAP\n(µV, log scale)", color=MUTED, fontsize=13)
    ax3.xaxis.set_major_formatter(seconds)
    for a in (ax, ax2, ax3):
        a.set_xlim(0, 60)

    final = {key: 100 * np.mean(traces[key]["ecap"] > setup["discomfort"]) for key in traces}
    say(fig, 0.05, 0.105, f"Over the whole minute: {final['open']:.1f}% of pulses above the discomfort level at a fixed current, "
                          f"{final['closed']:.1f}% with feedback.", t, 15.3, size=16, weight="bold")
    say(fig, 0.05, 0.068, "Holds over 200 draws from the calibration's posterior. Simulation only, on a synthetic posture scenario.",
        t, 16.0, size=14, color=MUTED)


def scene_assistant(fig, t, D):
    from matplotlib.patches import Circle
    chrome(fig, t, "Assistant tools", "An AI assistant answers correctly, and exactly,\nwhen it can run the model")
    b = D["benchmark"]
    ax = fig.add_axes([0.05, 0.36, 0.90, 0.36])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 22.5)
    ax.set_aspect("equal")
    ax.axis("off")
    names = {"lookup": "look up", "one_call": "one tool call", "several_steps": "several steps", "judgment": "judgment"}
    x, xs, previous = 21.0, [], None
    for kind in b["kinds"]:
        x += 5.2 if kind != previous and previous is not None else 3.1
        xs.append(x)
        previous = kind
    for kind in dict.fromkeys(b["kinds"]):
        members = [xs[i] for i, other in enumerate(b["kinds"]) if other == kind]
        ax.text(np.mean(members), 20.6, names[kind], color=MUTED, fontsize=14, ha="center", va="center",
                alpha=ramp(t, 0.6))
    rows = (("with_tools", "With the tools", BLUE, 15.0), ("without_tools", "Without the tools", ORANGE, 7.0))
    for arm, label, color, y in rows:
        ax.text(0, y, label, color=INK, fontsize=19, va="center", alpha=ramp(t, 0.6))
        for i, (x, right) in enumerate(zip(xs, b["correct"][arm])):
            a = ramp(t, 1.0 + 0.14 * i, 0.3)
            if a <= 0:
                continue
            if right:
                ax.add_patch(Circle((x, y), 1.15, facecolor=color, edgecolor="none", alpha=a))
            else:
                ax.add_patch(Circle((x, y), 1.05, facecolor="white", edgecolor=color, linewidth=2.5, alpha=a))
                ax.plot([x - 0.5, x + 0.5], [y - 0.5, y + 0.5], color=color, linewidth=2.5, alpha=a)
                ax.plot([x - 0.5, x + 0.5], [y + 0.5, y - 0.5], color=color, linewidth=2.5, alpha=a)
        total = sum(b["correct"][arm])
        ax.text(xs[-1] + 3.5, y, f"{total} of {len(xs)}", color=INK, fontsize=24, fontweight="bold", va="center",
                alpha=ramp(t, 3.8))
    with_tools, without = b["summary"]["with_tools"], b["summary"]["without_tools"]
    say(fig, 0.05, 0.31, "On the answers that are numbers", t, 4.8, size=18, weight="bold")
    say(fig, 0.05, 0.255, f"Largest error:  {with_tools['largest_error_pct']:g}% with the tools,  "
                          f"{without['largest_error_pct']:.0f}% without", t, 5.3, size=18)
    say(fig, 0.05, 0.207, f"Within 1% of the model:  {with_tools['within_1_pct']} of {with_tools['numeric_answers']} with the tools,  "
                          f"{without['within_1_pct']} of {without['numeric_answers']} without", t, 5.8, size=18)
    say(fig, 0.05, 0.135, "18 questions with reference answers computed from the model. Without the tools, the assistant has "
                          "only the model's written description.", t, 6.8, size=15, color=MUTED)
    say(fig, 0.05, 0.095, "Six tools served over the Model Context Protocol; assistant: Claude Opus 5.6.", t, 6.8, size=15,
        color=MUTED)
    say(fig, 0.05, 0.375, "filled = correct    crossed = wrong", t, 1.0, size=14, color=MUTED)


def scene_conclusion(fig, t, D):
    chrome(fig, t, "Conclusion", "What the project shows")
    lines = (("2 mm", "The recordings pin down one thing: how far the cord moves on lying down."),
             ("1.7×", "On held-out data the pulse-width response is too slow. Reported as a failure."),
             ("months → minutes", "Neural surrogates within 0.45% of NEURON made the calibration possible."),
             ("30% → 0.1%", "Feedback keeps the response below the discomfort level, in simulation."),
             ("18 of 18", "An AI assistant answers questions about the model correctly through its tools."))
    for j, (number, text) in enumerate(lines):
        at = 0.6 + 0.9 * j
        y = 0.755 - 0.105 * j
        say(fig, 0.05, y, number, t, at, size=27, weight="bold")
        say(fig, 0.32, y - 0.008, text, t, at + 0.15, size=18)
    say(fig, 0.05, 0.205, "One command reproduces the headline numbers. 212 tests run in CI.", t, 5.6, size=17, weight="bold")
    say(fig, 0.05, 0.158, "Research code: simulation only, calibrated to summary statistics from one study. Not a medical device.",
        t, 6.2, size=15, color=MUTED)
    say(fig, 0.05, 0.105, "github.com/SurajDhulipalla23/Closed-Loop-SCS-simulation", t, 6.8, size=17, color=MUTED)


SCENES = ((scene_title, 5.0), (scene_problem, 12.5), (scene_model, 10.5), (scene_surrogate, 14.5),
          (scene_calibration, 11.5), (scene_inference, 10.0), (scene_loop, 19.5),
          (scene_assistant, 11.0), (scene_conclusion, 11.0))
STARTS = np.concatenate([[0.0], np.cumsum([d for _, d in SCENES])])
TOTAL = float(STARTS[-1])


# --- rendering ----------------------------------------------------------------

def draw(fig, seconds, D):
    from matplotlib.patches import Rectangle
    fig.clear()
    j = int(np.clip(np.searchsorted(STARTS, seconds, side="right") - 1, 0, len(SCENES) - 1))
    scene, duration = SCENES[j]
    t = seconds - STARTS[j]
    scene(fig, t, D)
    # progress: one segment per scene
    for i, (_, d) in enumerate(SCENES):
        x0, x1 = 0.05 + 0.90 * STARTS[i] / TOTAL, 0.05 + 0.90 * STARTS[i + 1] / TOTAL - 0.004
        fig.add_artist(Rectangle((x0, 0.028), x1 - x0, 0.005, transform=fig.transFigure, facecolor=GRID, edgecolor="none"))
        done = np.clip((seconds - STARTS[i]) / d, 0, 1)
        if done > 0:
            fig.add_artist(Rectangle((x0, 0.028), (x1 - x0) * done, 0.005, transform=fig.transFigure, facecolor=MUTED,
                                     edgecolor="none"))
    # fade through white between scenes
    cover = max(1 - t / 0.35, (t - (duration - 0.3)) / 0.3) if 0 < j or t > 1 else (t - (duration - 0.3)) / 0.3
    if j == len(SCENES) - 1:
        cover = max(1 - t / 0.35, (t - (duration - 0.6)) / 0.6)
    if cover > 0:
        fig.add_artist(Rectangle((0, 0.045), 1, 1, transform=fig.transFigure, facecolor="white", edgecolor="none",
                                 alpha=min(cover, 1.0), zorder=100))


_STATE = {}


def _figure(data_path):
    if not _STATE:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams["font.family"] = "DejaVu Sans"
        _STATE["fig"] = plt.figure(figsize=SIZE_IN, dpi=DPI, facecolor="white")
        _STATE["data"] = pickle.loads(Path(data_path).read_bytes())
    return _STATE["fig"], _STATE["data"]


def _render(task):
    data_path, out, frames = task
    fig, D = _figure(data_path)
    for n in frames:
        draw(fig, n / FPS, D)
        fig.savefig(Path(out) / f"{n:05d}.png", dpi=DPI, facecolor="white", pil_kwargs=dict(compress_level=1))
    return len(frames)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, default=HERE / "overview.mp4")
    parser.add_argument("--work", type=Path, default=Path(tempfile.gettempdir()) / "scs_video",
                        help="folder for the collected data and the frames")
    parser.add_argument("--check", type=float, nargs="+", metavar="SECONDS", help="draw only the frames at these times")
    parser.add_argument("--reuse", action="store_true", help="reuse the collected data if it is there")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    data_path = args.work / "data.pkl"
    if not (args.reuse and data_path.exists()):
        prepare(data_path)
    if args.check:
        out = args.work / "check"
        out.mkdir(parents=True, exist_ok=True)
        fig, D = _figure(data_path)
        for seconds in args.check:
            draw(fig, seconds, D)
            fig.savefig(out / f"{seconds:07.2f}.png", dpi=DPI, facecolor="white")
        print(f"{len(args.check)} frames in {out}; the video is {TOTAL:.1f} s long")
        return

    frames = args.work / "frames"
    frames.mkdir(parents=True, exist_ok=True)
    for old in frames.glob("*.png"):
        old.unlink()
    n = int(round(TOTAL * FPS))
    chunks = [list(range(n))[i::args.workers * 4] for i in range(args.workers * 4)]
    with Pool(args.workers) as pool:
        done = 0
        for count in pool.imap_unordered(_render, [(data_path, frames, chunk) for chunk in chunks]):
            done += count
            print(f"{done}/{n} frames", flush=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS), "-i", str(frames / "%05d.png"),
                    "-c:v", "libx264", "-preset", "slow", "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                    str(args.out)], check=True)
    print(f"{args.out}: {TOTAL:.1f} s, {n} frames")
    # the README's copy: half size, 10 frames a second
    gif = args.out.with_suffix(".gif")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(args.out), "-vf",
                    "fps=10,scale=960:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=128:stats_mode=diff[p];"
                    "[b][p]paletteuse=dither=none:diff_mode=rectangle", str(gif)], check=True)
    print(gif)


if __name__ == "__main__":
    main()
