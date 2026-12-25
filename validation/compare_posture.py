"""Compare the model's posture effect with published human ECAP recordings.

    python -m validation.compare_posture

Reference: Brucker-Hahn et al., J Neural Eng 2023 (doi:10.1088/1741-2552/aceca4),
numbers in validation/data/brucker_hahn_2023.json. Uses the two fast ECAP
simulators: the uniform-medium one (control/data/plant.npz) and the
finite-element one (control/data/plant_fem.npz). `--strength-duration` re-runs
the NEURON thresholds behind the chronaxie comparison. Writes comparison.json
and posture_comparison.png to validation/results/.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from control.plant import BASELINE_MM, DISTANCE_RANGE_MM, EcapPlant

HERE = Path(__file__).parent
REFERENCE = HERE / "data" / "brucker_hahn_2023.json"
STRENGTH_DURATION = HERE / "data" / "strength_duration.json"
STRENGTH_DURATION_FEM = HERE / "data" / "strength_duration_fem.json"

# Finite-element model: posture is the dorsal CSF thickness, and the three
# values are the ones the published model uses.
FEM_PAIRS = {"3.2 to 2.0 mm": (3.2, 2.0), "4.4 to 3.2 mm": (4.4, 3.2), "4.4 to 2.0 mm": (4.4, 2.0)}

FAR_MM, NEAR_MM = BASELINE_MM, 3.5          # the repository's two postures
RECRUITED_AT_PT = 0.10                      # as the published model: "perception" = 10 % of fibers
SWEEP_FACTOR = 1.4                          # growth curve runs to 1.4 x that current
CURRENT_STEP_MA = 0.02
PULSE_WIDTHS_MS = (0.09, 0.12, 0.15, 0.2, 0.3)     # the range of the clinical recordings


# --- growth-curve features, as defined in the paper --------------------------

def current_at_recruitment(plant, distance_mm, fraction):
    """Smallest current [mA] that recruits this fraction of the fibers."""
    return plant.recruitment_current(fraction, distance_mm)


def growth_curve(plant, distance_mm, sweep_factor=SWEEP_FACTOR, step=CURRENT_STEP_MA):
    """ECAP amplitude against current, swept as in the published model."""
    top = sweep_factor * current_at_recruitment(plant, distance_mm, RECRUITED_AT_PT)
    current = np.arange(step, top + step, step)
    ecap, fraction = np.array([plant.ecap(i, distance_mm) for i in current]).T
    return current, ecap, fraction


def fit_hinge(current, ecap):
    """Least-squares fit of ECAP = growth_rate * max(0, current - threshold).
    Returns the ECAP threshold [mA] and the growth rate [uV/mA]."""
    best = (np.inf, np.nan, np.nan)
    for threshold in np.arange(current[0], current[-1], (current[1] - current[0]) / 2):
        x = np.clip(current - threshold, 0.0, None)
        if not x.any():
            continue
        slope = float(x @ ecap / (x @ x))
        error = float(np.sum((ecap - slope * x) ** 2))
        if error < best[0]:
            best = (error, float(threshold), slope)
    return best[1], best[2]


def features(plant, distance_mm, sweep_factor=SWEEP_FACTOR, step=CURRENT_STEP_MA):
    current, ecap, fraction = growth_curve(plant, distance_mm, sweep_factor, step)
    threshold, growth = fit_hinge(current, ecap)
    return dict(distance_mm=float(distance_mm), ecap_threshold_ma=threshold, growth_rate_uv_per_ma=growth,
                sweep_top_ma=float(current[-1]), ecap_at_top_uv=float(ecap[-1]),
                recruited_at_top_pct=float(100 * fraction[-1]))


def change(near, far):
    """Near posture relative to far, in the paper's terms."""
    return dict(ecap_threshold_lower_pct=100 * (1 - near["ecap_threshold_ma"] / far["ecap_threshold_ma"]),
                growth_rate_higher_pct=100 * (near["growth_rate_uv_per_ma"] / far["growth_rate_uv_per_ma"] - 1))


def scaling_only(threshold_lower_pct):
    """Growth-rate rise [%] if a posture change did nothing but rescale the
    current every fiber needs: the curve is squeezed along the current axis."""
    return 100 * (1 / (1 - np.asarray(threshold_lower_pct) / 100) - 1)


# --- recruitment at equal ECAP ----------------------------------------------

def recruited_at_equal_ecap(plant, far_fraction, far_mm=FAR_MM, near_mm=NEAR_MM):
    """Recruit `far_fraction` of the fibers in the far posture, then find the
    recruitment that gives the same ECAP in the near posture."""
    far_current = current_at_recruitment(plant, far_mm, far_fraction)
    ecap, far_recruited = plant.ecap(far_current, far_mm)
    near_current = plant.current_for(ecap, near_mm)
    near_recruited = plant.ecap(near_current, near_mm)[1]
    return dict(ecap_uv=ecap, far_recruited_pct=100 * far_recruited, near_recruited_pct=100 * near_recruited,
                far_current_ma=far_current, near_current_ma=near_current,
                far_over_near=far_recruited / near_recruited)


# --- the finite-element model -------------------------------------------------

def published_pairs(reference):
    """The published model's change in (ECAP threshold drop, growth-rate rise)
    [%] for each pair of dorsal CSF thicknesses, thicker to thinner."""
    published = reference["published_model"]["dorsal_csf_mm"]
    near, far = published["3.2_to_2.0"], published["3.2_to_4.4"]
    return {"3.2 to 2.0 mm": (near["ecap_threshold_lower_pct"], near["growth_rate_higher_pct"]),
            "4.4 to 3.2 mm": (100 * (1 - 1 / (1 + far["ecap_threshold_higher_pct"] / 100)),
                              100 * (1 / (1 - far["growth_rate_lower_pct"] / 100) - 1)),
            "4.4 to 2.0 mm": (100 * (1 - (1 - near["ecap_threshold_lower_pct"] / 100)
                                     / (1 + far["ecap_threshold_higher_pct"] / 100)),
                              100 * ((1 + near["growth_rate_higher_pct"] / 100)
                                     / (1 - far["growth_rate_lower_pct"] / 100) - 1))}


def finite_element(reference):
    """The same comparison for the finite-element simulator, at the published
    model's three dorsal CSF thicknesses. None if that simulator is not built."""
    from control import plant_fem
    if not plant_fem.DATA_PATH.exists():
        return None
    plant = EcapPlant(plant_fem.DATA_PATH)
    postures = {d: features(plant, d) for d in sorted({d for pair in FEM_PAIRS.values() for d in pair})}
    published = published_pairs(reference)
    pairs = {}
    for label, (thick, thin) in FEM_PAIRS.items():
        pairs[label] = dict(change(postures[thin], postures[thick]),
                            published_ecap_threshold_lower_pct=published[label][0],
                            published_growth_rate_higher_pct=published[label][1])
        pairs[label]["scaling_only_growth_rate_higher_pct"] = float(
            scaling_only(pairs[label]["ecap_threshold_lower_pct"]))
    thick = max(postures)
    thinner = np.round(np.arange(thick - 0.1, plant.posture_range[0] - 0.001, -0.1), 2)
    sweep = [dict(change(features(plant, d), postures[thick]), dcsf_mm=float(d)) for d in thinner]
    equal_ecap = []
    for row in reference["published_model"]["fibers_at_equal_ecap"]:
        far_fraction = row["far_4.4_mm"] / reference["published_model"]["fibers"]
        equal_ecap.append(dict(recruited_at_equal_ecap(plant, far_fraction, far_mm=4.4, near_mm=2.0),
                               published_far_over_near=row["far_4.4_mm"] / row["near_2.0_mm"],
                               published_far_recruited_pct=100 * far_fraction))
    return dict(postures={f"{d:g}": f for d, f in postures.items()}, pairs=pairs, sweep_from_thickest=sweep,
                wider_sweep_check=change(features(plant, 2.0, 2.0), features(plant, 4.4, 2.0)),
                recruitment_at_equal_ecap=equal_ecap)


def fem_strength_duration_thresholds(workers=8, dcsf=3.2):
    """NEURON thresholds of the finite-element population at each pulse width."""
    from fem import fields, population
    from surrogate import simulate
    field = fields.load()
    cases = [case for pw in PULSE_WIDTHS_MS for case in population.cases(field, dcsf, pw_ms=pw)]
    amps, _ = simulate.solve_cases(cases, workers)
    amps = amps.reshape(len(PULSE_WIDTHS_MS), -1)
    return dict(pulse_width_ms=list(PULSE_WIDTHS_MS), fibers=amps.shape[1], dcsf_mm=dcsf,
                threshold_ma_at_10pct=[float(np.quantile(row, RECRUITED_AT_PT, method="higher")) for row in amps],
                threshold_ma_median=[float(np.median(row)) for row in amps])


# --- strength-duration -------------------------------------------------------

def strength_duration_thresholds(workers=8, per_site=20):
    """NEURON thresholds of a sample of the far-posture fibers at each pulse width."""
    from surrogate import recruitment, simulate
    cases = []
    for pw in PULSE_WIDTHS_MS:
        for case in recruitment.population("far", per_site):
            cases.append(dict(case, pw_ms=pw))
    amps, _ = simulate.solve_cases(cases, workers)
    amps = amps.reshape(len(PULSE_WIDTHS_MS), -1)
    return dict(pulse_width_ms=list(PULSE_WIDTHS_MS), fibers=amps.shape[1],
                threshold_ma_at_10pct=[float(np.quantile(row, RECRUITED_AT_PT, method="higher")) for row in amps],
                threshold_ma_median=[float(np.median(row)) for row in amps])


def weiss_fit(pulse_width_ms, threshold_ma):
    """Rheobase [mA] and chronaxie [us] from threshold charge = rheobase * (pw + chronaxie)."""
    pw = np.asarray(pulse_width_ms)
    slope, intercept = np.polyfit(pw, np.asarray(threshold_ma) * pw, 1)
    return dict(rheobase_ma=float(slope), chronaxie_us=float(1000 * intercept / slope))


# --- figure ------------------------------------------------------------------

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"


def _axis(ax, title):
    ax.set_xlim(0, 85)
    ax.set_ylim(0, 520)
    ax.set_xlabel("Drop in ECAP threshold (%)")
    ax.set_title(title, loc="left", fontsize=10, color=MUTED)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRID)
    ax.tick_params(colors=MUTED, length=0)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.xaxis.label.set_color(MUTED)
    ax.yaxis.label.set_color(MUTED)


def _references(ax, reference, pair_labels):
    """What both panels share: the scaling-only line, the published model's
    three pairs of dorsal CSF thickness, and the patients."""
    x = np.linspace(0, 80, 200)
    ax.plot(x, scaling_only(x), color=MUTED, linewidth=1, linestyle=(0, (4, 3)))
    ax.annotate("only the current\neach fiber needs\nchanges", (77, scaling_only(77)), xytext=(6, -2),
                textcoords="offset points", color=MUTED, fontsize=9, va="top")
    pairs = published_pairs(reference)
    ax.plot(*zip(*pairs.values()), "s", color=ORANGE, markersize=8, markeredgecolor="white",
            markeredgewidth=2, linestyle="none", label="Published model, thinner CSF layer")
    if pair_labels:
        for label, (px, py) in pairs.items():
            ax.annotate(label, (px, py), xytext=(8, -4), textcoords="offset points", color=INK, fontsize=9, va="top")
    mixed = reference["patients"]["mixed_model_supine_vs_seated"]
    mx, my = mixed["ecap_threshold_lower_pct"], mixed["growth_rate_higher_pct"]
    ax.errorbar(mx["estimate"], my["estimate"],
                xerr=[[mx["estimate"] - mx["ci95"][0]], [mx["ci95"][1] - mx["estimate"]]],
                yerr=[[my["estimate"] - my["ci95"][0]], [my["ci95"][1] - my["estimate"]]],
                fmt="D", color=AQUA, markersize=8, markeredgecolor="white", markeredgewidth=2,
                elinewidth=2, label="Patients, seated to supine (estimate, 95% CI)")
    ax.annotate("12 patients", (mx["estimate"], my["estimate"]), xytext=(-9, -7),
                textcoords="offset points", ha="right", va="top", color=INK, fontsize=9)
    return pairs


def plot(sweep, ours, reference, path, plt, fem=None):
    fig, axes = plt.subplots(1, 2 if fem else 1, figsize=(13.5 if fem else 7.5, 5.2), sharey=True, squeeze=False)
    axes = axes[0]

    # uniform medium: the cord moved closer to a point source
    ax = axes[0]
    _references(ax, reference, pair_labels=True)
    ax.plot([c["ecap_threshold_lower_pct"] for c in sweep], [c["growth_rate_higher_pct"] for c in sweep],
            color=BLUE, linewidth=2, label="This model, cord moved closer from 5.0 mm")
    ax.plot(ours["ecap_threshold_lower_pct"], ours["growth_rate_higher_pct"], "o", color=BLUE,
            markersize=8, markeredgecolor="white", markeredgewidth=2)
    ax.annotate(f"to {NEAR_MM} mm", (ours["ecap_threshold_lower_pct"], ours["growth_rate_higher_pct"]),
                xytext=(-8, 4), textcoords="offset points", ha="right", color=INK, fontsize=9)
    _axis(ax, "Uniform medium, point source" if fem else "")
    ax.set_ylabel("Rise in ECAP growth rate (%)")
    ax.legend(loc="upper left", frameon=False, fontsize=9, labelcolor=MUTED)

    # finite-element model: the same three pairs of CSF thickness as the published model
    if fem:
        ax = axes[1]
        published = _references(ax, reference, pair_labels=False)
        for label, pair in fem["pairs"].items():
            mine = (pair["ecap_threshold_lower_pct"], pair["growth_rate_higher_pct"])
            ax.plot(*zip(mine, published[label]), color=MUTED, linewidth=1, zorder=1)     # same pair, two models
            ax.annotate(label, mine, xytext=(-9, 4), textcoords="offset points", ha="right", color=INK, fontsize=9)
        mine, = ax.plot([c["ecap_threshold_lower_pct"] for c in fem["pairs"].values()],
                        [c["growth_rate_higher_pct"] for c in fem["pairs"].values()], "o", color=BLUE,
                        markersize=8, markeredgecolor="white", markeredgewidth=2, linestyle="none")
        _axis(ax, "Finite-element model, layered tissue")
        ax.legend([mine], ["This model, same pairs of CSF thickness as the published model"],
                  loc="upper left", frameon=False, fontsize=9, labelcolor=MUTED)

    fig.suptitle("When the cord moves closer, how much steeper does the ECAP grow?", x=0.01, ha="left",
                 fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


# --- main --------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--strength-duration", action="store_true",
                        help="re-run the NEURON thresholds for the chronaxie comparison (about 3 min)")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out", type=Path, default=HERE / "results")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    reference = json.loads(REFERENCE.read_text())
    patients = reference["patients"]
    plant = EcapPlant()

    far, near = features(plant, FAR_MM), features(plant, NEAR_MM)
    ours = change(near, far)

    # every closer distance the simulator covers, relative to the far posture
    distances = np.round(np.arange(FAR_MM - 0.1, DISTANCE_RANGE_MM[0] - 0.001, -0.1), 2)
    sweep = [dict(change(features(plant, d), far), distance_mm=float(d)) for d in distances]

    # the distance at which the model's threshold drop equals the patients'
    target = patients["mixed_model_supine_vs_seated"]["ecap_threshold_lower_pct"]["estimate"]
    drops = np.array([c["ecap_threshold_lower_pct"] for c in sweep])
    matched = None
    if drops.max() >= target:
        d_match = float(np.interp(target, drops, distances))
        matched = dict(change(features(plant, d_match), far), distance_mm=d_match)

    medians = patients["median"]
    median_change = change(medians["supine"], medians["seated"])

    published = reference["published_model"]["fibers_at_equal_ecap"]
    equal_ecap = []
    for row in published:
        far_fraction = row["far_4.4_mm"] / reference["published_model"]["fibers"]
        equal_ecap.append(dict(recruited_at_equal_ecap(plant, far_fraction),
                               published_far_over_near=row["far_4.4_mm"] / row["near_2.0_mm"],
                               published_far_recruited_pct=100 * far_fraction))

    fem = finite_element(reference)

    if args.strength_duration:
        STRENGTH_DURATION.write_text(json.dumps(strength_duration_thresholds(args.workers), indent=2))
        STRENGTH_DURATION_FEM.write_text(json.dumps(fem_strength_duration_thresholds(args.workers), indent=2))
    strength = json.loads(STRENGTH_DURATION.read_text()) if STRENGTH_DURATION.exists() else None
    weiss = weiss_fit(strength["pulse_width_ms"], strength["threshold_ma_at_10pct"]) if strength else None
    if fem and STRENGTH_DURATION_FEM.exists():
        fem_strength = json.loads(STRENGTH_DURATION_FEM.read_text())
        fem["strength_duration"] = dict(
            weiss_fit(fem_strength["pulse_width_ms"], fem_strength["threshold_ma_at_10pct"]), thresholds=fem_strength)

    result = dict(
        definitions=dict(
            ecap_threshold="hinge point of a least-squares fit ECAP = growth_rate * max(0, current - threshold)",
            sweep=f"0 to {SWEEP_FACTOR} x the current that recruits {100 * RECRUITED_AT_PT:.0f}% of fibers",
            far_mm=FAR_MM, near_mm=NEAR_MM),
        model=dict(far=far, near=near, near_vs_far=ours, scaling_only_growth_rate_higher_pct=float(
            scaling_only(ours["ecap_threshold_lower_pct"]))),
        model_matched_to_patient_threshold_drop=matched,
        model_sweep=sweep,
        wider_sweep_check=change(features(plant, NEAR_MM, 2.0), features(plant, FAR_MM, 2.0)),
        patients=dict(mixed_model=patients["mixed_model_supine_vs_seated"], medians=medians,
                      medians_supine_vs_seated=median_change),
        recruitment_at_equal_ecap=equal_ecap,
        strength_duration=dict(model=weiss, model_thresholds=strength,
                               patients=patients["strength_duration"],
                               published_model=reference["published_model"]["strength_duration"]),
        finite_element=fem,
    )
    (args.out / "comparison.json").write_text(json.dumps(result, indent=2))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plot(sweep, ours, reference, args.out / "posture_comparison.png", plt, fem)

    show = lambda c: f"threshold -{c['ecap_threshold_lower_pct']:.1f} %, growth rate +{c['growth_rate_higher_pct']:.1f} %"
    print(f"model  far  {FAR_MM} mm: ET {far['ecap_threshold_ma']:.2f} mA, {far['growth_rate_uv_per_ma']:.1f} uV/mA "
          f"(sweep to {far['sweep_top_ma']:.2f} mA, {far['ecap_at_top_uv']:.0f} uV, {far['recruited_at_top_pct']:.0f} % recruited)")
    print(f"model  near {NEAR_MM} mm: ET {near['ecap_threshold_ma']:.2f} mA, {near['growth_rate_uv_per_ma']:.1f} uV/mA "
          f"(sweep to {near['sweep_top_ma']:.2f} mA, {near['ecap_at_top_uv']:.0f} uV, {near['recruited_at_top_pct']:.0f} % recruited)")
    print("model near vs far:      ", show(ours), f"(scaling only: +{result['model']['scaling_only_growth_rate_higher_pct']:.1f} %)")
    print("  with a wider sweep:   ", show(result["wider_sweep_check"]))
    if matched:
        print(f"model at matched drop:   {show(matched)} (near distance {matched['distance_mm']:.2f} mm)")
    print("patients (mixed model):  threshold -65.7 %, growth rate +178.5 %")
    print("patients (medians):     ", show(median_change))
    for row in equal_ecap:
        print(f"equal ECAP {row['ecap_uv']:.0f} uV: far {row['far_recruited_pct']:.1f} % vs near {row['near_recruited_pct']:.1f} % "
              f"recruited, ratio {row['far_over_near']:.2f} (published model {row['published_far_over_near']:.2f})")
    if weiss:
        print(f"chronaxie: model {weiss['chronaxie_us']:.0f} us, rheobase {weiss['rheobase_ma']:.2f} mA; patients median "
              f"{patients['strength_duration']['chronaxie_us']['median']} us")
    if fem:
        print("\nfinite-element model")
        for d, f in fem["postures"].items():
            print(f"  dorsal CSF {d} mm: ET {f['ecap_threshold_ma']:.2f} mA, {f['growth_rate_uv_per_ma']:.1f} uV/mA "
                  f"(sweep to {f['sweep_top_ma']:.2f} mA, {f['ecap_at_top_uv']:.0f} uV, {f['recruited_at_top_pct']:.0f} % recruited)")
        for label, c in fem["pairs"].items():
            print(f"  {label}: {show(c)} (scaling only +{c['scaling_only_growth_rate_higher_pct']:.1f} %); published model "
                  f"-{c['published_ecap_threshold_lower_pct']:.1f} %, +{c['published_growth_rate_higher_pct']:.1f} %")
        print("  4.4 to 2.0 mm with a wider sweep:", show(fem["wider_sweep_check"]))
        for row in fem["recruitment_at_equal_ecap"]:
            print(f"  equal ECAP {row['ecap_uv']:.0f} uV: far {row['far_recruited_pct']:.1f} % vs near {row['near_recruited_pct']:.1f} % "
                  f"recruited, ratio {row['far_over_near']:.2f} (published model {row['published_far_over_near']:.2f})")
        if "strength_duration" in fem:
            print(f"  chronaxie {fem['strength_duration']['chronaxie_us']:.0f} us, rheobase {fem['strength_duration']['rheobase_ma']:.2f} mA")


if __name__ == "__main__":
    main()
