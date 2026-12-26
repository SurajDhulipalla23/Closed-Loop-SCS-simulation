"""Does the choice of fiber population explain the growth-rate error?

    python -m validation.population --build        # simulator for the wide population; needs NEURON
    python -m validation.population --check        # surrogate against NEURON on that population
    python -m validation.population --reference    # full-model runs to check the simulator against
    python -m validation.population                # the comparison -> validation/results/population.json

Add --model mrg for the same four steps with the MRG fiber (mrg/README.md),
and --configuration clinical for a guarded cathode and a bipolar recording
in place of a single cathode and a tripolar recording.

The finite-element model overstates how much the ECAP growth rate rises when
the cord moves toward the lead (validation/README.md). Its fibers sit in a
small block of the dorsal columns with diameters of 9 +- 1 um; the published
model it is compared with (Brucker-Hahn et al. 2023) spreads fibers of 6 to
15.9 um over the dorsal half of the cord. This script tests whether that
difference is the cause.

One population is simulated: fibers of every diameter from 6 to 15.9 um at 47
sites across the dorsal half of the cord. Any narrower population is that one
with some fibers counted less or not at all (EcapPlant.with_weights), so every
variant below comes from the same simulations and differs only in the
population it assumes.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from control.plant import EcapPlant
from validation import compare_posture

HERE = Path(__file__).parent
DATA = HERE.parent / "control" / "data"
RESULTS = HERE / "results"
MODELS = ("sweeney", "mrg", "mrg_sensory")
# Electrodes as (offset along the lead [mm], weight): the clinical
# configuration is the one control/inceptiv.py uses.
PITCH = 7.0
CONFIGURATIONS = {
    "monopolar": dict(contacts=None, recording=None),          # one cathode, distant return; tripolar recording
    "clinical": dict(contacts=((0.0, 1.0), (-PITCH, -0.5), (PITCH, -0.5)),     # guarded cathode
                     recording=((0.0, 1.0), (PITCH, -1.0))),                   # bipolar, 35 and 42 mm away
}


def suffix(model="sweeney", configuration="monopolar"):
    return ("" if model == "sweeney" else f"_{model}") + ("" if configuration == "monopolar" else f"_{configuration}")


plant_path = lambda model="sweeney", configuration="monopolar": DATA / f"plant_population{suffix(model, configuration)}.npz"
reference_path = lambda model="sweeney", configuration="monopolar": (
    DATA / f"full_model_reference_population{suffix(model, configuration)}.json")
check_path = lambda model="sweeney", configuration="monopolar": (
    HERE / "data" / f"population_surrogate_check{suffix(model, configuration)}.json")
PLANT_PATH, REFERENCE_PATH = plant_path(), reference_path()

TEMPLATE_POSTURES = np.arange(1.5, 5.01, 0.5)       # dorsal CSF thickness [mm] the waveforms are stored at
POSTURES = (2.0, 3.2, 4.4)
BLOCK = dict(half_width=1.0, depth=1.8)             # the block of sites the repository used so far
HALVING_UM = (8.0, 4.0, 2.0)                        # fiber numbers halve every so many um of diameter
HISTOLOGY_LABELS = {"zander_2020": "Zander et al. 2020", "lee_2011": "Lee et al. 2011"}
CHECK_CASES = 600


def fiber_model(model="sweeney"):
    """(field, fibers) of the simulated population."""
    from fem import fields, population
    field = fields.load(fields.DORSAL_HALF_PATH)
    return field, population.superset(field.n_sites, model=model)


def build(workers=8, model="sweeney", configuration="monopolar"):
    from control import plant_fem
    from fem import fields
    _, fibers = fiber_model(model)
    plant_fem.build(plant_path(model, configuration), workers, field_path=fields.DORSAL_HALF_PATH, fibers=fibers,
                    template_postures=TEMPLATE_POSTURES, fiber_model=model, **CONFIGURATIONS[configuration])


def refresh(model="sweeney", configuration="monopolar"):
    """After the fiber's surrogate was retrained: its thresholds into the built simulator."""
    from control import plant_fem
    from fem import fields
    _, fibers = fiber_model(model)
    plant_fem.refresh_thresholds(plant_path(model, configuration), CONFIGURATIONS[configuration]["contacts"],
                                 fields.DORSAL_HALF_PATH, fibers, model)


def reference(workers=8, model="sweeney", configuration="monopolar"):
    from control import plant_fem
    from fem import fields
    _, fibers = fiber_model(model)
    plant_fem.full_model_reference(reference_path(model, configuration), workers, plant_path(model, configuration),
                                   field_path=fields.DORSAL_HALF_PATH, fibers=fibers,
                                   postures={"near": 2.0, "far": 4.4}, drives=(1.4,), fiber_model=model,
                                   **CONFIGURATIONS[configuration])


def check_surrogate(workers=8, n=CHECK_CASES, seed=0, model="sweeney", configuration="monopolar"):
    """NEURON thresholds of a random sample of the wide population, against
    the surrogate thresholds the simulator uses."""
    import fiber_models
    from fem import population
    from surrogate import fields as windows, simulate, train
    field, (d_um, offset, site) = fiber_model(model)
    rng = np.random.default_rng(seed)
    rows = rng.choice(len(d_um), n, replace=False)
    dcsf = rng.choice(POSTURES, n)
    contacts = CONFIGURATIONS[configuration]["contacts"]
    phi = np.stack([population.stimulus(field, d_um[[i]], offset[[i]], site[[i]], c, contacts, model)[0]
                    for i, c in zip(rows, dcsf)])
    biphasic = fiber_models.get(model).pulse == "biphasic"       # the pulse this fiber's simulator is built for
    cases = [dict(d_um=d_um[i], offset=offset[i], pw_ms=population.PW_MS, phi=p, model=model,
                  gap_ms=simulate.GAP_MS if biphasic else None)
             for i, p in zip(rows, phi)]
    truth, _ = simulate.solve_cases(cases, workers)
    shape, scale = windows.normalize(windows.drive(phi))
    path, flag = fiber_models.get(model).biphasic_surrogate() if biphasic else (fiber_models.get(model).surrogate_path, 0.0)
    log_thr, sigma = train.load_ensemble(path).predict(
        dict(shape=shape, scale=scale, d_um=d_um[rows], log_pw=np.full(n, np.log10(population.PW_MS)),
             biphasic=np.full(n, flag)))
    error = 100 * (10 ** log_thr / truth - 1)

    def summary(mask):
        e = np.abs(error[mask])
        return dict(n=int(mask.sum()), median_abs_pct=float(np.median(e)), p95_abs_pct=float(np.quantile(e, 0.95)),
                    max_abs_pct=float(e.max()))

    in_block = (field.site_x[site[rows]] <= BLOCK["half_width"]) & (field.site_depth[site[rows]] <= BLOCK["depth"])
    out = dict(all=summary(np.ones(n, bool)),
               sites_in_the_block=summary(in_block), sites_outside_the_block=summary(~in_block),
               diameter_6_to_12_um=summary(d_um[rows] <= 12), diameter_above_12_um=summary(d_um[rows] > 12),
               # the fibers that decide the growth curve: the first quarter recruited in each posture
               lowest_threshold_quarter=summary(np.concatenate(
                   [truth[dcsf == c] <= np.quantile(truth[dcsf == c], 0.25) for c in POSTURES])[np.argsort(
                       np.concatenate([np.flatnonzero(dcsf == c) for c in POSTURES]))]),
               signed_mean_pct=float(error.mean()))
    out_path = check_path(model, configuration)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


# --- the populations compared ------------------------------------------------

BLOCK_NARROW = "small block, 9 ± 1 µm"
HALF_NARROW = "dorsal half, 9 ± 1 µm"
BLOCK_WIDE = "small block, 6 to 15.9 µm"
HALF_WIDE = "dorsal half, 6 to 15.9 µm"
PAIR = "4.4 to 2.0 mm"
BOOTSTRAPS = 200
BOOTSTRAP_STEP_MA = 0.1


def populations():
    """Name -> weights(plant) for each assumed population. The four main ones
    cross where the fibers are with which diameters they have; the others
    vary how fast fiber numbers fall with diameter across the dorsal half."""
    from fem import fields, population
    field = fields.load(fields.DORSAL_HALF_PATH)
    weigh = lambda **kw: (lambda plant: population.weights(field.site_x, field.site_depth, plant.site,
                                                           plant.diameters, **kw))
    halving = lambda um: (lambda d: population.falling_density(d, um / np.log(2)))
    main = {
        BLOCK_NARROW: weigh(**BLOCK, density=population.normal_density),
        HALF_NARROW: weigh(density=population.normal_density),
        BLOCK_WIDE: weigh(**BLOCK),
        HALF_WIDE: weigh(),
    }
    density = {f"numbers halve every {um:g} µm": weigh(density=halving(um)) for um in HALVING_UM}
    # the two published readings of the histology (validation/data/dorsal_column_histology.json)
    from validation import calibrate
    for name, row in calibrate.anatomy().items():
        scale = 1 / row["steepness_per_um"]
        density[f"histology, {HISTOLOGY_LABELS[name]}"] = weigh(density=lambda d, scale=scale: population.falling_density(d, scale))
    return main, density


def compare(plant, reference, step=compare_posture.CURRENT_STEP_MA):
    """Posture features and their changes, as validation.compare_posture
    reports them for the finite-element simulator."""
    postures = {d: compare_posture.features(plant, d, step=step) for d in POSTURES}
    published = compare_posture.published_pairs(reference)
    pairs = {}
    for label, (thick, thin) in compare_posture.FEM_PAIRS.items():
        pairs[label] = dict(compare_posture.change(postures[thin], postures[thick]),
                            published_ecap_threshold_lower_pct=published[label][0],
                            published_growth_rate_higher_pct=published[label][1])
        pairs[label]["scaling_only_growth_rate_higher_pct"] = float(
            compare_posture.scaling_only(pairs[label]["ecap_threshold_lower_pct"]))
    return dict(postures={f"{d:g}": f for d, f in postures.items()}, pairs=pairs)


def equal_ecap(plant, reference):
    out = []
    for row in reference["published_model"]["fibers_at_equal_ecap"]:
        far_fraction = row["far_4.4_mm"] / reference["published_model"]["fibers"]
        out.append(dict(compare_posture.recruited_at_equal_ecap(plant, far_fraction, far_mm=4.4, near_mm=2.0),
                        published_far_over_near=row["far_4.4_mm"] / row["near_2.0_mm"]))
    return out


def _bootstrap_task(task):
    """Growth-rate rise and threshold drop (4.4 to 2.0 mm) of every population
    for one resampling of the simulated fibers."""
    seed, reference, path = task
    plant = EcapPlant(path)
    counts = np.random.default_rng(seed).multinomial(plant.n_fibers, np.full(plant.n_fibers, 1 / plant.n_fibers))
    main, density = populations()
    out = []
    for weights in list(main.values()) + list(density.values()):
        pair = compare(plant.with_weights(weights(plant) * counts), reference, BOOTSTRAP_STEP_MA)["pairs"][PAIR]
        out.append((pair["ecap_threshold_lower_pct"], pair["growth_rate_higher_pct"]))
    return out


def plot(results, reference, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    blue, orange, ink, muted, grid = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
    patients = reference["patients"]["mixed_model_supine_vs_seated"]["growth_rate_higher_pct"]
    published = next(iter(results["populations"].values()))["pairs"][PAIR]["published_growth_rate_higher_pct"]
    rows = results["populations"]
    names = list(rows)
    fig, ax = plt.subplots(figsize=(7.6, 3.6))
    for y, name in enumerate(names):
        low, high = rows[name]["growth_rate_interval90_pct"]
        ax.plot([low, high], [y, y], color=blue, lw=2, solid_capstyle="round", zorder=2)
        value = rows[name]["pairs"][PAIR]["growth_rate_higher_pct"]
        ax.scatter(value, y, s=70, color=blue, edgecolor="white", linewidth=1.5, zorder=3)
        ax.annotate(f"+{value:.0f}%", (high, y), xytext=(7, 0), textcoords="offset points", va="center",
                    fontsize=9.5, color=ink)
    ax.axvspan(*patients["ci95"], color=orange, alpha=0.18, lw=0, zorder=0)
    ax.axvline(patients["estimate"], color=orange, lw=1.5, zorder=1)
    ax.axvline(published, color=muted, lw=1.2, ls=(0, (4, 3)), zorder=1)
    ax.annotate("patients", (patients["ci95"][0], -0.72), xytext=(-5, 0), textcoords="offset points", ha="right",
                va="center", fontsize=9, color=ink)
    ax.annotate("published model", (published, -0.72), xytext=(5, 0), textcoords="offset points", ha="left",
                va="center", fontsize=9, color=ink)
    ax.set_yticks(range(len(names)), names, fontsize=9.5, color=ink)
    ax.set_ylim(len(names) - 0.5, -1.05)
    ax.set_xlim(0, 620)
    ax.set_xlabel("Rise in ECAP growth rate when the CSF thins from 4.4 to 2.0 mm", fontsize=9.5, color=ink)
    ax.xaxis.set_major_formatter(lambda v, _: f"+{v:.0f}%")
    ax.set_title("Simulated fiber population: where the fibers are, and their diameters", fontsize=10.5,
                 color=ink, loc="left", pad=8)
    ax.grid(axis="x", color=grid, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, labelsize=9, colors=muted)
    ax.tick_params(axis="y", labelcolor=ink)
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


VARIANTS = [("Sweeney fiber, single cathode", "sweeney", "monopolar"),
            ("Sweeney fiber, guarded cathode", "sweeney", "clinical"),
            ("MRG fiber, guarded cathode", "mrg", "clinical")]


def plot_variants(reference, path):
    """The narrow block against the wide population for each fiber model and
    electrode configuration that has been run."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    blue, orange, ink, muted, grid = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
    patients = reference["patients"]["mixed_model_supine_vs_seated"]["growth_rate_higher_pct"]
    found = [(label, json.loads((RESULTS / f"population{suffix(m, c)}.json").read_text())["populations"])
             for label, m, c in VARIANTS if (RESULTS / f"population{suffix(m, c)}.json").exists()]
    published = found[0][1][HALF_WIDE]["pairs"][PAIR]["published_growth_rate_higher_pct"]
    fig, ax = plt.subplots(figsize=(7.6, 1.5 + 0.75 * len(found)))
    for y, (label, rows) in enumerate(found):
        narrow = rows[BLOCK_NARROW]["pairs"][PAIR]["growth_rate_higher_pct"]
        wide = rows[HALF_WIDE]["pairs"][PAIR]["growth_rate_higher_pct"]
        ax.plot([wide, narrow], [y, y], color=blue, lw=2, zorder=2)
        ax.scatter(narrow, y, s=70, facecolor="white", edgecolor=blue, linewidth=2, zorder=3)
        ax.scatter(wide, y, s=70, color=blue, edgecolor="white", linewidth=1.5, zorder=3)
        ax.annotate(f"+{narrow:.0f}%", (narrow, y), xytext=(9, 0), textcoords="offset points", va="center",
                    fontsize=9.5, color=ink)
        ax.annotate(f"+{wide:.0f}%", (wide, y), xytext=(0, 9), textcoords="offset points", ha="center",
                    fontsize=9.5, color=ink)
    ax.axvspan(*patients["ci95"], color=orange, alpha=0.18, lw=0, zorder=0)
    ax.axvline(patients["estimate"], color=orange, lw=1.5, zorder=1)
    ax.axvline(published, color=muted, lw=1.2, ls=(0, (4, 3)), zorder=1)
    ax.annotate("patients", (patients["ci95"][0], -0.78), xytext=(-5, 0), textcoords="offset points", ha="right",
                va="center", fontsize=9, color=ink)
    ax.annotate("published model", (published, -0.78), xytext=(5, 0), textcoords="offset points", ha="left",
                va="center", fontsize=9, color=ink)
    ax.scatter([], [], s=70, facecolor="white", edgecolor=blue, linewidth=2, label="small block, 9 ± 1 µm")
    ax.scatter([], [], s=70, color=blue, edgecolor="white", linewidth=1.5, label="dorsal half, 6 to 15.9 µm")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2 if len(found) > 2 else -0.28), ncol=2, frameon=False,
              fontsize=9, handletextpad=0.3)
    ax.set_yticks(range(len(found)), [label for label, _ in found], fontsize=9.5, color=ink)
    ax.set_ylim(len(found) - 0.5, -1.1)
    ax.set_xlim(0, 700)
    ax.set_xlabel("Rise in ECAP growth rate when the CSF thins from 4.4 to 2.0 mm", fontsize=9.5, color=ink)
    ax.xaxis.set_major_formatter(lambda v, _: f"+{v:.0f}%")
    ax.set_title("A wider fiber population lowers the rise in every version of the model", fontsize=10.5,
                 color=ink, loc="left", pad=8)
    ax.grid(axis="x", color=grid, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, labelsize=9, colors=muted)
    ax.tick_params(axis="y", labelcolor=ink)
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--reference", action="store_true")
    parser.add_argument("--refresh", action="store_true",
                        help="put the current surrogate's thresholds into the built simulator")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--model", default="sweeney", choices=MODELS)
    parser.add_argument("--configuration", default="monopolar", choices=sorted(CONFIGURATIONS))
    args = parser.parse_args()
    which = (args.model, args.configuration)
    if args.build:
        return build(args.workers, *which)
    if args.refresh:
        return refresh(*which)
    if args.check:
        return check_surrogate(args.workers, model=args.model, configuration=args.configuration)
    if args.reference:
        return reference(args.workers, *which)

    import multiprocessing as mp
    reference_data = json.loads(compare_posture.REFERENCE.read_text())
    plant = EcapPlant(plant_path(*which))
    main_set, density = populations()
    results = {"populations": {}, "density": {}}
    for group, variants in (("populations", main_set), ("density", density)):
        for name, weights in variants.items():
            variant = plant.with_weights(weights(plant))
            results[group][name] = dict(compare(variant, reference_data),
                                        recruitment_at_equal_ecap=equal_ecap(variant, reference_data))
    with mp.get_context("spawn").Pool(args.workers) as pool:
        draws = np.array(pool.map(_bootstrap_task, [(seed, reference_data, plant_path(*which)) for seed in range(BOOTSTRAPS)]))
    rows = [row for group in ("populations", "density") for row in results[group].values()]
    for i, row in enumerate(rows):
        row["ecap_threshold_interval90_pct"] = np.quantile(draws[:, i, 0], [0.05, 0.95]).tolist()
        row["growth_rate_interval90_pct"] = np.quantile(draws[:, i, 1], [0.05, 0.95]).tolist()
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"population{suffix(*which)}.json").write_text(json.dumps(results, indent=2) + "\n")
    plot(results, reference_data, RESULTS / f"population{suffix(*which)}.png")
    plot_variants(reference_data, RESULTS / "population_variants.png")

    print(f"{'population':<34}{'threshold':>10}{'growth rate (90% interval)':>30}{'scaling only':>14}")
    for group in ("populations", "density"):
        for name, r in results[group].items():
            p = r["pairs"][PAIR]
            low, high = r["growth_rate_interval90_pct"]
            print(f"{name:<34}{-p['ecap_threshold_lower_pct']:>9.1f}%{p['growth_rate_higher_pct']:>+10.0f}%"
                  f"  ({low:+.0f} to {high:+.0f})".ljust(64) + f"{p['scaling_only_growth_rate_higher_pct']:>+8.0f}%")
    p = rows[0]["pairs"][PAIR]
    print(f"{'published model':<34}{-p['published_ecap_threshold_lower_pct']:>9.1f}%"
          f"{p['published_growth_rate_higher_pct']:>+10.0f}%")


if __name__ == "__main__":
    main()
