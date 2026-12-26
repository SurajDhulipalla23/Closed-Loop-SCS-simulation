"""Calibrate the model to published patient statistics, using the surrogate.

    python -m validation.calibrate [--model sweeney|mrg|mrg_sensory]     # half an hour, no NEURON
    python -m validation.calibrate --plot                                # figures for the models already run

The electrodes are the clinical ones by default (guarded cathode, bipolar
recording); --configuration monopolar uses one cathode and a tripolar
recording, as the earlier comparisons do.

Five things the model needs are not known for the patients: the thickness of
the CSF behind the cord when seated and when lying down, how fiber numbers
fall with diameter, how many large fibers the dorsal half of the cord holds,
and the pulse width each recording used. This script asks which values of
those five are consistent with four published numbers (Brucker-Hahn et al.
2023, twelve patients measured in both postures): the median ECAP threshold
and growth rate when seated, and how much each changed on lying down.

Every combination on a grid is scored, 1.4 million of them. That is only
possible because nothing in the loop runs NEURON:

- thresholds of the 1,410 simulated fibers come from the surrogate, for every
  solved posture and six pulse widths;
- any diameter distribution is the same fibers counted differently
  (EcapPlant.with_weights);
- the ECAP is assembled from stored single-fiber waveforms (control/plant.py),
  and scales in proportion to the number of fibers.

The growth curve is read the way the clinic reads it: from zero up to the
current where the ECAP reaches the patients' median ECAP at discomfort.
At that size only a few percent of the fibers are firing: a handful of the
1,410 simulated ones. So each simulated fiber is resolved into 64 sub-fibers
with their own surrogate thresholds, 90,240 in all (EcapPlant.with_cells).

The pulse is the patients': biphasic. The surrogates of the two MRG fibers
were trained on biphasic pulses, including NEURON thresholds of this
population with the patients' electrodes (mrg/surrogate.py --population), so
their thresholds are for that pulse directly. The Sweeney surrogate knows the
cathodic phase only; its thresholds are multiplied by the effect of the
second phase as measured in NEURON (validation/pulse_shape.py), which for
that fiber is nothing. Two earlier routes for the MRG fiber are kept for
comparison: --second-phase general uses the network that never saw this
population, --second-phase factor the cathodic network times the measured
factor. --pulse cathodic leaves the second phase out.

Two things are then predicted and compared with data the fit never saw: the
chronaxie and rheobase of the ECAP threshold.

The recordings do not bound the number of fibers, only a combination of the
number and the diameter mix. Histology does (data/dorsal_column_histology.json),
so every result is also given with the population restricted to the range
two published readings of the histology span ("with_anatomy").

Needs the fast simulator for the wide population (validation/population.py
--build) and the fields at the finer positions (fem/build.py --dense). With
--reuse it needs neither: it starts from the stored feature table.
"""
import argparse
import json
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np

import fiber_models
from control.plant import EcapPlant

HERE = Path(__file__).parent
REFERENCE = HERE / "data" / "brucker_hahn_2023.json"
RESULTS = HERE / "results"
MODELS = ("sweeney", "mrg", "mrg_sensory")
CONFIGURATION = "clinical"


def _tag(model, configuration, second_phase=None):
    """Name of a run in file names. `second_phase` is "general" or "factor"
    for the two earlier routes to the second phase (see the top of the file),
    which exist only for a fiber that has a biphasic surrogate."""
    earlier = second_phase in ("general", "factor") and fiber_models.get(model).biphasic_surrogate() is not None
    return model + ("" if configuration == CONFIGURATION else f"_{configuration}") + (f"_{second_phase}" if earlier else "")


PW_GRID = np.array([0.09, 0.10, 0.12, 0.15, 0.20, 0.30])        # [ms]
PW_RECORDED = (0.10, 0.20)                                       # posture recordings used 100 to 200 us
DCSF_GRID = np.round(np.arange(1.5, 5.001, 0.1), 2)             # [mm]
STEEPNESS = np.round(np.linspace(0.0, 1.0, 11), 2)              # e-folds of fiber number lost per um of diameter
N_GRID = np.geomspace(3_000, 1_000_000, 51)                      # fibers of 6 to 15.9 um in the dorsal half
N_UNIT = 30_000                                                  # the count the stored waveforms are scaled to
CURVE_POINTS = 600
FIT_POINTS = 240


# --- what the patients tell us -----------------------------------------------

def targets(reference):
    """The four numbers the model is fitted to, each as (log value, log SD).

    The changes between postures come with confidence intervals. The medians
    do not, so their uncertainty is taken as the standard error of a median
    of twelve patients, with the spread between patients estimated from the
    published range over all 45 patients (a range of 45 values spans about
    4.4 standard deviations)."""
    p = reference["patients"]
    n = p["subjects_with_both_postures"]

    def change(key, sign):
        row = p["mixed_model_supine_vs_seated"][key]
        ratio = lambda pct: 1 + sign * pct / 100
        low, high = sorted(np.log([ratio(row["ci95"][0]), ratio(row["ci95"][1])]))
        return float(np.log(ratio(row["estimate"]))), float((high - low) / (2 * 1.96))

    def median(key):
        low, high = p["all_datasets"][key]["range"]
        spread = np.log(high / low) / 4.4
        return float(np.log(p["median"]["seated"][key])), float(1.2533 * spread / np.sqrt(n))

    return {
        "ecap_threshold_seated_ma": median("ecap_threshold_ma"),
        "growth_rate_seated_uv_per_ma": median("growth_rate_uv_per_ma"),
        "ecap_threshold_change": change("ecap_threshold_lower_pct", -1),
        "growth_rate_change": change("growth_rate_higher_pct", +1),
    }


# --- what histology tells us ---------------------------------------------------

HISTOLOGY = HERE / "data" / "dorsal_column_histology.json"


def anatomy():
    """The fiber population according to histology, in this model's terms:
    how steeply fiber numbers fall with diameter [e-folds per um] and how
    many fibers of 6 to 15.9 um the modelled part of the cord holds, for each
    of the two published readings of the one histological study.

    The steepness is the slope of log count against diameter over the groups
    from about 7 um up. The count is the density of those groups, continued
    down to 6 um along that slope, times the white-matter area the simulated
    sites stand for. The density was measured in the superficial dorsal
    columns; like the published models, this applies it to all of it."""
    from fem import fields, geometry
    data = json.loads(HISTOLOGY.read_text())
    area_mm2 = 2 * fields.load(fields.DORSAL_HALF_PATH).n_sites * geometry.SITE_STEP ** 2      # both sides
    out = {}
    for name, row in data["readings"].items():
        d = np.array(row["diameter_um"])
        share = np.array(row.get("count", row.get("share_pct")), float)
        share = share / share.sum() if "count" in row else share / 100           # of all fibers
        fit = slice(1, len(d) - 1 if row["last_group_holds_all_larger"] else len(d))
        steepness = -np.polyfit(d[fit], np.log(share[fit]), 1)[0]
        lower_edge = 0.5 * (d[0] + d[1])                                          # of the second group
        density = share[1:].sum() * data["density_all_fibers_per_1000_um2"] * np.exp(steepness * (lower_edge - 6.0))
        out[name] = dict(steepness_per_um=float(steepness), fibers=float(density * 1e3 * area_mm2),
                         density_6_um_up_per_mm2=float(density * 1e3), area_mm2=float(area_mm2))
    return out


def anatomical_prior():
    """Prior weight of every (steepness, fiber count) on the grid: 1 inside
    the range the two readings of the histology span, 0 outside. The edges
    are rounded outward to the grid."""
    readings = anatomy().values()
    steep = sorted(r["steepness_per_um"] for r in readings)
    count = sorted(r["fibers"] for r in readings)
    step = STEEPNESS[1] - STEEPNESS[0]
    in_steep = (STEEPNESS >= steep[0] - step) & (STEEPNESS <= steep[1] + step)
    ratio = N_GRID[1] / N_GRID[0]
    in_count = (N_GRID >= count[0] / ratio) & (N_GRID <= count[1] * ratio)
    return in_steep[:, None] * in_count[None, :] * 1.0


# --- the dense population ----------------------------------------------------

SUB_DIAMETERS = 4          # diameters per sub-site within each fiber's band of diameters


def cell_thresholds(model, tables, seed=0, contacts=None, biphasic=False, general=False):
    """Thresholds [mA] of the sub-fibers of every simulated fiber's cell,
    shape (pulse widths, fibers, solved postures, sub-fibers).

    A simulated fiber stands for the fibers within 0.2 mm of its site and
    within its 0.33 um band of diameters. Its cell is filled with 64
    sub-fibers: 16 points of the cord (fem/build.py --dense) times 4
    diameters. Their thresholds come from the surrogate at 0.1 ms; at other
    pulse widths they are scaled by the ratio the cell's own fiber shows in
    `tables`. Needs fem/data/fields_dense.npz."""
    from control import plant_fem
    from fem import fields, population
    coarse, dense = fields.load(fields.DORSAL_HALF_PATH), fields.load(fields.DENSE_PATH)
    d_um, _, site = population.superset(coarse.n_sites, model=model)
    per_site = len(d_um) // coarse.n_sites
    low, high = population.SUPERSET_D_UM
    band = (high - low) / per_site
    stratum = np.arange(len(d_um)) % per_site
    points = max(np.bincount(dense.cell))
    rng = np.random.default_rng(seed)

    sub_site = np.empty((len(d_um), points, SUB_DIAMETERS), int)
    for s in range(coarse.n_sites):
        inside = np.flatnonzero(dense.cell == s)
        sub_site[site == s] = np.resize(inside, points)[None, :, None]       # cells cut by gray matter repeat points
    sub_d = low + band * (stratum[:, None, None] + (np.arange(SUB_DIAMETERS) + rng.random(sub_site.shape))
                          / SUB_DIAMETERS)
    sub_d = np.clip(sub_d, *fiber_models.get(model).d_range)
    offset = np.array([fiber_models.get(model).node_offset(d) for d in sub_d.ravel()])
    thresholds = plant_fem.surrogate_thresholds(dense, sub_d.ravel(), offset, sub_site.ravel(), contacts, model,
                                                biphasic=biphasic, general=general)
    thresholds = thresholds.reshape(len(d_um), -1, thresholds.shape[1]).transpose(0, 2, 1)   # (fibers, postures, subs)
    reference = int(np.argmin(np.abs(PW_GRID - plant_fem.PW_MS)))
    return (thresholds[None] * (tables / tables[reference])[..., None]).astype(np.float32)


def threshold_tables(model, contacts=None, biphasic=False, general=False):
    """Surrogate thresholds [mA] of every fiber, shape (pulse widths, fibers,
    solved postures), and the population they belong to. With `biphasic`
    they are for the biphasic pulse (the model must have a surrogate for it)."""
    from control import plant_fem
    from fem import fields, population
    field = fields.load(fields.DORSAL_HALF_PATH)
    d_um, offset, site = population.superset(field.n_sites, model=model)
    tables = np.stack([plant_fem.surrogate_thresholds(field, d_um, offset, site, contacts, model, pw, biphasic, general)
                       for pw in PW_GRID])
    return field, d_um, site, tables


# --- growth curves on the grid -----------------------------------------------

_state = {}


def biphasic_factor(model, d_um):
    """Biphasic over cathodic-only threshold for each pulse width of PW_GRID
    and each fiber, shape (pulse widths, fibers): measured with the full
    fiber model on a sample (validation/pulse_shape.py) and interpolated over
    diameter. For a surrogate trained on the cathodic phase alone."""
    from validation import pulse_shape
    part = json.loads(pulse_shape.out_path(model).read_text())["against_pulse_width"]
    assert np.allclose(part["pulse_widths_ms"], PW_GRID)
    diameters = [row["d_um"] for row in part["by_diameter"]]
    ratio = np.array([row["ratio"] for row in part["by_diameter"]])          # (diameters, pulse widths)
    return np.stack([np.interp(d_um, diameters, ratio[:, k]) for k in range(len(PW_GRID))])


def _init_curves(plant_path, tables, cells_path, site_x, site_depth, site, d_um, factor):
    _state.update(plant=EcapPlant(plant_path), tables=tables, cells=np.load(cells_path, mmap_mode="r"),
                  site_x=site_x, site_depth=site_depth, site=site, d_um=d_um, factor=factor)


def _curves_task(task):
    """Growth curves at every posture for one pulse width and one diameter
    distribution: (currents, ECAP for N_UNIT fibers, fraction recruited)."""
    from fem import population
    i_pw, steepness = task
    s = _state
    scale = np.inf if steepness == 0 else 1 / steepness
    weights = population.weights(s["site_x"], s["site_depth"], s["site"], s["d_um"],
                                 density=lambda d: population.falling_density(d, scale))
    factor = s["factor"][i_pw]
    plant = (s["plant"].with_thresholds(s["tables"][i_pw] * factor[:, None])
             .with_cells(np.array(s["cells"][i_pw]) * factor[:, None, None]).with_weights(weights))
    out = np.empty((len(DCSF_GRID), 3, CURVE_POINTS))
    for i, dcsf in enumerate(DCSF_GRID):
        # points crowd toward the first fiber's threshold: with many fibers the
        # ECAP reaches the patients' ceiling within a few percent of it
        low = 0.9 * plant.thresholds(dcsf)[weights > 0].min()
        top = plant.recruitment_current(0.6, dcsf)
        current = low + (top - low) * (np.arange(1, CURVE_POINTS + 1) / CURVE_POINTS) ** 3
        ecap, fraction = np.array([plant.ecap(c, dcsf) for c in current]).T
        out[i] = current, ecap, fraction
    return out


def growth_curves(plant_path, tables, cells_path, field, site, d_um, workers, factor=None):
    tasks = [(i, float(s)) for i in range(len(PW_GRID)) for s in STEEPNESS]
    factor = np.ones((len(PW_GRID), len(d_um))) if factor is None else factor
    with mp.get_context("spawn").Pool(workers, initializer=_init_curves,
                                      initargs=(plant_path, tables, cells_path, field.site_x, field.site_depth,
                                                site, d_um, factor)) as pool:
        parts = pool.map(_curves_task, tasks, chunksize=1)
    return np.stack(parts).reshape(len(PW_GRID), len(STEEPNESS), len(DCSF_GRID), 3, CURVE_POINTS)


def read_curve(current, ecap, fraction, ceiling_uv):
    """ECAP threshold [mA], growth rate [uV/mA] and fraction recruited at the
    top, for a sweep from zero to the current where the ECAP reaches
    ceiling_uv. Returns nans if the curve never gets there."""
    above = np.flatnonzero(ecap >= ceiling_uv)
    if len(above) == 0 or above[0] == 0:
        return np.nan, np.nan, np.nan
    k = above[0]
    f = (ceiling_uv - ecap[k - 1]) / (ecap[k] - ecap[k - 1])
    top = current[k - 1] + f * (current[k] - current[k - 1])
    sweep = top * np.arange(1, FIT_POINTS + 1) / FIT_POINTS
    e = np.interp(sweep, current, ecap, left=0.0)
    x = np.clip(sweep[None, :] - np.linspace(0, top, 2 * FIT_POINTS, endpoint=False)[:, None], 0.0, None)
    slope = x @ e / np.einsum("ij,ij->i", x, x)
    best = int(np.argmin(((e[None, :] - slope[:, None] * x) ** 2).sum(axis=1)))
    return top * best / (2 * FIT_POINTS), float(slope[best]), float(fraction[k - 1] + f * (fraction[k] - fraction[k - 1]))


def feature_tables(curves, ceiling_uv):
    """ECAP threshold, growth rate and recruitment at the ceiling for every
    (pulse width, steepness, posture, fiber count)."""
    out = np.full(curves.shape[:3] + (len(N_GRID), 3), np.nan)
    for index in np.ndindex(curves.shape[:3]):
        current, ecap, fraction = curves[index]
        for j, n in enumerate(N_GRID):
            out[index + (j,)] = read_curve(current, ecap * n / N_UNIT, fraction, ceiling_uv)
    return out


# --- the posterior -----------------------------------------------------------

def posterior(features, target, population_prior=None):
    """Log likelihood of every (pulse width, steepness, seated CSF, lying CSF,
    fiber count) and its prior weight. Priors are flat: over pulse widths of
    100 to 200 us, over the steepness grid, over CSF thicknesses with lying
    thinner than seated, and over the logarithm of the fiber count.
    population_prior, shape (steepness, fiber count), narrows the last two:
    see anatomical_prior()."""
    recorded = np.flatnonzero((PW_GRID >= PW_RECORDED[0] - 1e-9) & (PW_GRID <= PW_RECORDED[1] + 1e-9))
    with np.errstate(divide="ignore", invalid="ignore"):          # nan where the ECAP never reaches the ceiling
        threshold, growth = np.log(features[recorded, ..., 0]), np.log(features[recorded, ..., 1])
    seated = lambda a: a[:, :, :, None, :]
    lying = lambda a: a[:, :, None, :, :]
    with np.errstate(invalid="ignore"):
        terms = {
            "ecap_threshold_seated_ma": seated(threshold),
            "growth_rate_seated_uv_per_ma": seated(growth),
            "ecap_threshold_change": lying(threshold) - seated(threshold),
            "growth_rate_change": lying(growth) - seated(growth),
        }
    with np.errstate(invalid="ignore"):
        log_like = sum(-0.5 * ((terms[name] - mean) / sd) ** 2 for name, (mean, sd) in target.items())
    log_like = np.where(np.isfinite(log_like), log_like, -np.inf)
    thinner = (DCSF_GRID[None, :] < DCSF_GRID[:, None])[None, None, :, :, None]       # [seated, lying]
    pw = PW_GRID[recorded]
    pw_weight = np.gradient(pw) if len(pw) > 1 else np.ones(1)
    prior = thinner * pw_weight[:, None, None, None, None] * np.ones_like(log_like)
    if population_prior is not None:
        prior = prior * population_prior[None, :, None, None, :]
    return recorded, log_like, prior / prior.sum(), terms


def weighted_quantiles(values, weights, q=(0.05, 0.5, 0.95)):
    values, weights = np.ravel(values), np.ravel(weights)
    keep = np.isfinite(values) & (weights > 0)
    order = np.argsort(values[keep])
    cumulative = np.cumsum(weights[keep][order])
    return [float(values[keep][order][min(np.searchsorted(cumulative, p * cumulative[-1]), len(order) - 1)])
            for p in q]


def strength_duration(features, i_steep, i_dcsf, i_n):
    """Weiss fit of the ECAP threshold against pulse width: charge = rheobase
    * (pulse width + chronaxie). Returns (chronaxie [us], rheobase [mA])."""
    threshold = features[:, i_steep, i_dcsf, i_n, 0]
    slope, intercept = np.polyfit(PW_GRID, threshold * PW_GRID, 1)
    return 1e3 * intercept / slope, slope


def summarize(features, target, reference, draws=4000, seed=0, population_prior=None):
    recorded, log_like, prior, terms = posterior(features, target, population_prior)
    weight = np.exp(log_like - log_like.max()) * prior
    weight /= weight.sum()
    shape = weight.shape
    grids = dict(pulse_width_ms=PW_GRID[recorded], steepness_per_um=STEEPNESS, csf_seated_mm=DCSF_GRID,
                 csf_lying_mm=DCSF_GRID, fibers=N_GRID)
    axes = list(grids)
    index = np.indices(shape)
    out = {"parameters": {}, "fit": {}, "predictions": {}}

    for k, name in enumerate(axes):
        marginal = weight.sum(axis=tuple(a for a in range(5) if a != k))
        low, mid, high = weighted_quantiles(grids[name][index[k]], weight)
        out["parameters"][name] = dict(median=mid, interval90=[low, high], grid=grids[name].tolist(),
                                       marginal=marginal.tolist())
    out["parameters"]["csf_change_mm"] = dict(zip(
        ("low", "median", "high"), weighted_quantiles(DCSF_GRID[index[2]] - DCSF_GRID[index[3]], weight)))

    best = np.unravel_index(int(np.argmax(np.where(prior > 0, log_like, -np.inf))), shape)
    out["best"] = {name: float(grids[name][i]) for name, i in zip(axes, best)}
    out["best"]["log_likelihood"] = float(log_like[best])
    # how much of the prior the data leave standing, and the evidence for model comparison
    out["log_evidence"] = float(np.log((np.exp(log_like - log_like.max()) * prior).sum()) + log_like.max())
    for name, (mean, sd) in target.items():
        full = np.broadcast_to(terms[name], shape)
        low, mid, high = weighted_quantiles(full, weight)
        as_value = (lambda v: 100 * (np.exp(v) - 1)) if name.endswith("change") else np.exp
        out["fit"][name] = dict(patients=float(as_value(mean)), patients_log_sd=sd,
                                model_best=float(as_value(full[best])), model_median=float(as_value(mid)),
                                model_interval90=[float(as_value(low)), float(as_value(high))],
                                z_best=float((full[best] - mean) / sd))

    # predictions from posterior draws
    rng = np.random.default_rng(seed)
    flat = rng.choice(weight.size, draws, p=weight.ravel())
    i_pw, i_steep, i_seated, i_lying, i_n = np.unravel_index(flat, shape)
    recruited = features[..., 2]
    chron, rheo = np.array([strength_duration(features, s, d, n) for s, d, n in zip(i_steep, i_seated, i_n)]).T
    summary = lambda v: dict(zip(("low", "median", "high"), np.nanquantile(v, [0.05, 0.5, 0.95]).tolist()))
    sd = reference["patients"]["strength_duration"]
    firing = lambda i_dcsf: recruited[recorded[i_pw], i_steep, i_dcsf, i_n]

    def held_out(values, key):
        """A prediction against the patients' median, in standard errors of
        that median (estimated as for the fitted medians, see `targets`)."""
        row = sd[key]
        log_sd = 1.2533 * np.log(row["range"][1] / row["range"][0]) / 4.4 / np.sqrt(sd["subjects"])
        stats = summary(values)
        return dict(stats, patients_median=row["median"], patients_range=row["range"], patients_log_sd=float(log_sd),
                    z=float(np.log(stats["median"] / row["median"]) / log_sd))

    out["predictions"] = {
        "chronaxie_us": held_out(chron, "chronaxie_us"),
        "rheobase_ma": held_out(rheo, "rheobase_ma"),
        "recruited_at_discomfort_seated_pct": summary(100 * firing(i_seated)),
        "recruited_at_discomfort_lying_pct": summary(100 * firing(i_lying)),
        "fibers_firing_at_discomfort_seated": summary(N_GRID[i_n] * firing(i_seated)),
        "fibers_firing_at_discomfort_lying": summary(N_GRID[i_n] * firing(i_lying)),
    }
    # steepness and fiber count trade against each other; how strongly
    out["correlation_steepness_log_fibers"] = float(np.corrcoef(STEEPNESS[i_steep], np.log(N_GRID[i_n]))[0, 1])
    out["joint_csf"] = weight.sum(axis=(0, 1, 4)).tolist()                   # [seated, lying]
    # what the data say about the population alone: the best log likelihood at each (steepness, fiber count)
    out["population_profile"] = np.where(prior > 0, log_like, -np.inf).max(axis=(0, 2, 3)).tolist()
    return out


# --- figures -------------------------------------------------------------------

BLUE, ORANGE, GREEN, INK, MUTED, GRID = "#257de0", "#f47230", "#12996f", "#191919", "#666666", "#e6e6e6"
MODEL_STYLE = {"sweeney": ("Sweeney fiber", BLUE), "mrg": ("MRG fiber", ORANGE),
               "mrg_sensory": ("MRG fiber, sensory variant", GREEN)}


def _load_results():
    found = {m: RESULTS / f"calibration_{m}.json" for m in MODEL_STYLE}          # clinical configuration
    return {m: json.loads(path.read_text()) for m, path in found.items() if path.exists()}


def plot_fit(results, out):
    """Model over patients for the four fitted numbers and the two that were
    not fitted, on one ratio axis."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ratio = lambda pct: 1 + pct / 100
    rows = [("fit", "ecap_threshold_seated_ma", "ECAP threshold, seated", "{:.1f} mA", None),
            ("fit", "growth_rate_seated_uv_per_ma", "Growth rate, seated", "{:.0f} µV/mA", None),
            ("fit", "ecap_threshold_change", "Threshold, lying ÷ seated", "{:.2f}", ratio),
            ("fit", "growth_rate_change", "Growth rate, lying ÷ seated", "{:.2f}", ratio),
            ("predictions", "chronaxie_us", "Chronaxie", "{:.0f} µs", None),
            ("predictions", "rheobase_ma", "Rheobase", "{:.1f} mA", None)]
    fig, ax = plt.subplots(figsize=(9.2, 3.4 + 0.9 * len(results)))
    first = next(iter(results.values()))
    y_of = {}
    for k, (group, key, label, fmt, convert) in enumerate(rows):
        y = -k - (0.6 if group == "predictions" else 0)
        y_of[key] = y
        convert = convert or (lambda v: v)
        if group == "fit":
            patients = convert(first[group][key]["patients"])
            half = 1.645 * first[group][key]["patients_log_sd"]
            band = np.exp(-half), np.exp(half)
        else:
            patients = first[group][key]["patients_median"]
            band = [v / patients for v in first[group][key]["patients_range"]]
        ax.fill_betweenx([y - 0.4, y + 0.4], *band, color=GRID, lw=0)
        ax.text(0.0105, y + 0.1, label, ha="left", va="center", color=INK, fontsize=10)
        ax.text(0.0105, y - 0.2, "patients " + fmt.format(patients), ha="left", va="center", color=MUTED, fontsize=8)
        for j, (model, result) in enumerate(results.items()):
            row, (name, color) = result[group][key], MODEL_STYLE[model]
            if group == "fit":
                mid, (low, high) = convert(row["model_median"]), [convert(v) for v in row["model_interval90"]]
            else:
                mid, low, high = row["median"], row["low"], row["high"]
            yy = y + 0.72 * (0.5 - (j + 0.5) / len(results))          # the models one above the other inside the band
            ax.plot([low / patients, high / patients], [yy, yy], color=color, lw=2, solid_capstyle="round")
            ax.plot(mid / patients, yy, "o", color=color, ms=6.5, mec="white", mew=1.2)
            ax.text(max(high / patients, mid / patients) * 1.1, yy, fmt.format(mid), color=INK, fontsize=8,
                    va="center", bbox=dict(facecolor="white", edgecolor="none", pad=0.6, alpha=0.75))
    ax.axvline(1, color=MUTED, lw=1)
    top = 0.75
    ax.text(1.06, top, "agreement", ha="left", va="bottom", color=MUTED, fontsize=8.5)
    ax.text(0.0105, top, "FITTED", color=MUTED, fontsize=8.5, va="bottom")
    ax.text(0.0105, y_of["chronaxie_us"] + 0.62, "PREDICTED, NOT FITTED", color=MUTED, fontsize=8.5, va="bottom")
    for j, (model, _) in enumerate(results.items()):
        name, color = MODEL_STYLE[model]
        ax.plot([], [], "o-", color=color, lw=2, ms=7, mec="white", mew=1.2, label=f"{name}: median and 90% interval")
    ax.fill_betweenx([], 1, 1, color=GRID, label="patients: 90% interval (fitted), range (predicted)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.11), ncol=1, frameon=False, fontsize=8.5,
              handlelength=2.2)
    ax.set_xscale("log")
    ax.set_xlim(0.01, 12)
    ax.set_ylim(min(y_of.values()) - 0.6, top + 0.35)
    ax.set_xticks([0.1, 0.2, 0.5, 1, 2, 5])
    ax.set_xticklabels(["0.1", "0.2", "0.5", "1", "2", "5"])
    ax.minorticks_off()
    ax.set_yticks([])
    ax.set_xlabel("model ÷ patients", color=MUTED, fontsize=9)
    ax.tick_params(colors=MUTED, length=0, labelsize=8.5)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.set_title("Every fiber fits the posture data; on pulse width the sensory variant is closest, and still too slow"
                 if len(results) > 1 else "Fit and predictions of the calibrated model",
                 loc="left", color=INK, fontsize=11, pad=10)
    fig.tight_layout()
    fig.savefig(out, dpi=200, facecolor="white")
    plt.close(fig)


def plot_parameters(results, out):
    """What the four patient numbers say about each unknown: one small panel
    per parameter, every panel scaled to its own peak."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = [("csf_seated_mm", "CSF thickness, seated (mm)", False),
              ("csf_lying_mm", "CSF thickness, lying (mm)", False),
              ("csf_change", "Thinning on lying down (mm)", False),
              ("fibers", "Fibers of 6 to 15.9 µm (thousands)", True),
              ("steepness_per_um", "Fall in fiber number (e-folds per µm)", False),
              ("pulse_width_ms", "Pulse width (µs)", False)]
    fig, axes = plt.subplots(2, 3, figsize=(9.2, 4.6))
    for ax, (key, label, log) in zip(axes.ravel(), panels):
        for model, result in results.items():
            name, color = MODEL_STYLE[model]
            if key == "csf_change":
                joint = np.array(result["joint_csf"])
                change = np.round(DCSF_GRID[:, None] - DCSF_GRID[None, :], 2)
                grid = np.unique(change[change > 0])
                marginal = np.array([joint[change == g].sum() for g in grid])
            else:
                grid = np.array(result["parameters"][key]["grid"])
                marginal = np.array(result["parameters"][key]["marginal"])
            if key == "fibers":
                grid = grid / 1e3
            if key == "pulse_width_ms":
                grid = grid * 1e3
                marginal = marginal / np.gradient(grid)          # unevenly spaced: show density, not mass
            ax.plot(grid, marginal / marginal.max(), color=color, lw=2, marker="o" if len(grid) < 12 else None,
                    ms=4, label=name)
        if log:
            ax.set_xscale("log")
            ax.set_xticks([3, 10, 30, 100, 300])
            ax.set_xticklabels(["3", "10", "30", "100", "300"])
            ax.minorticks_off()
        ax.set_ylim(0, 1.12)
        ax.set_yticks([])
        ax.set_xlabel(label, color=INK, fontsize=9)
        ax.tick_params(colors=MUTED, length=0, labelsize=8.5)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
    if len(results) > 1:
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, frameon=False, fontsize=8.5, loc="upper left", bbox_to_anchor=(0.012, 0.945),
                   ncol=len(results), handlelength=1.4, columnspacing=1.6)
    fig.suptitle("What four patient numbers say about each unknown (posterior, each panel scaled to its peak)",
                 x=0.02, ha="left", color=INK, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.9 if len(results) > 1 else 0.95), h_pad=1.6)
    fig.savefig(out, dpi=200, facecolor="white")
    plt.close(fig)


def plot_population(result, out):
    """How well the recordings can be fitted at each fiber population, with
    what histology says about it."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    profile = np.array(result["population_profile"])               # (steepness, fiber count)
    drop = np.clip(profile.max() - profile, 0, 8)                  # log likelihood below the best fit
    fig, ax = plt.subplots(figsize=(8.4, 4.6))
    cmap = LinearSegmentedColormap.from_list("fit", [BLUE, "#a9cdf5", "#f4f8fd"])
    step = STEEPNESS[1] - STEEPNESS[0]
    ratio = np.sqrt(N_GRID[1] / N_GRID[0])
    mesh = ax.pcolormesh(np.append(N_GRID / ratio, N_GRID[-1] * ratio) / 1e3,
                         np.append(STEEPNESS - step / 2, STEEPNESS[-1] + step / 2), drop, cmap=cmap, vmin=0, vmax=8)
    prior = anatomical_prior()
    counts, steeps = N_GRID[prior.any(axis=0)], STEEPNESS[prior.any(axis=1)]
    box = [counts[0] / ratio / 1e3, counts[-1] * ratio / 1e3, steeps[0] - step / 2, steeps[-1] + step / 2]
    ax.plot([box[0], box[1], box[1], box[0], box[0]], [box[2], box[2], box[3], box[3], box[2]], color=INK, lw=1.5)
    ax.text(box[0] * 0.92, box[3] - 0.02, "range the histology allows", ha="right", va="top", color=INK, fontsize=9)
    ax.text(box[0] * 0.92, box[3] - 0.09, "(two readings of it, orange)", ha="right", va="top", color=MUTED, fontsize=8.5)
    labels = {"zander_2020": "Zander et al. 2020", "lee_2011": "Lee et al. 2011"}
    for name, row in result["anatomy"].items():
        ax.plot(row["fibers"] / 1e3, row["steepness_per_um"], "o", color=ORANGE, ms=8, mec="white", mew=1.5)
        ax.text(row["fibers"] / 1e3 * 1.1, row["steepness_per_um"], labels[name], color=INK, fontsize=8.5,
                ha="left", va="center")
    ax.set_xscale("log")
    ax.set_xticks([3, 10, 30, 100, 300, 1000])
    ax.set_xticklabels(["3", "10", "30", "100", "300", "1,000"])
    ax.minorticks_off()
    ax.set_xlabel("Fibers of 6 to 15.9 µm in the dorsal half of the cord (thousands)", color=MUTED, fontsize=9)
    ax.set_ylabel("Fall in fiber number with diameter (e-folds per µm)", color=MUTED, fontsize=9)
    ax.tick_params(colors=MUTED, length=0, labelsize=8.5)
    for side in ax.spines.values():
        side.set_visible(False)
    bar = fig.colorbar(mesh, ax=ax, pad=0.02, ticks=[0, 2, 4, 6, 8])
    bar.ax.set_yticklabels(["best fit", "2", "4", "6", "8 or more"])
    bar.set_label("log likelihood below the best fit", color=MUTED, fontsize=9)
    bar.ax.tick_params(colors=MUTED, length=0, labelsize=8.5)
    bar.outline.set_visible(False)
    ax.set_title("The recordings fix a combination of fiber count and diameter mix; histology supplies the rest",
                 loc="left", color=INK, fontsize=11, pad=10)
    fig.tight_layout()
    fig.savefig(out, dpi=200, facecolor="white")
    plt.close(fig)


def plot():
    results = _load_results()
    plot_fit(results, RESULTS / "calibration.png")
    plot_parameters(results, RESULTS / "calibration_parameters.png")
    from control import calibrated
    if calibrated.MODEL in results:                      # the fiber the calibrated simulator uses
        plot_population(results[calibrated.MODEL], RESULTS / "calibration_population.png")
    print(f"wrote calibration.png, calibration_parameters.png and calibration_population.png for {', '.join(results)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", default="sweeney", choices=MODELS)
    parser.add_argument("--configuration", default=CONFIGURATION, choices=("clinical", "monopolar"))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--reuse", action="store_true",
                        help="reuse the growth curves of the last run, or the stored features")
    parser.add_argument("--plot", action="store_true", help="only draw the figures")
    parser.add_argument("--pulse", choices=("biphasic", "cathodic"), default="biphasic",
                        help="the patients' pulse shape (default), or the cathodic phase alone")
    parser.add_argument("--second-phase", choices=("surrogate", "general", "factor"), default="surrogate",
                        help="where the effect of the second phase comes from: the fiber's biphasic surrogate "
                             "if it has one (default), the one that never saw this population, or the cathodic "
                             "surrogate times the factor measured in NEURON")
    args = parser.parse_args()
    if args.plot:
        return plot()
    from validation import population as study
    tag = _tag(args.model, args.configuration, args.second_phase)
    # thresholds straight from a surrogate trained on biphasic pulses, where the fiber has one
    direct = (args.pulse == "biphasic" and args.second_phase != "factor"
              and fiber_models.get(args.model).biphasic_surrogate() is not None)
    general = args.second_phase == "general"
    # the cached thresholds are for the biphasic pulse when they come straight from such a surrogate
    cached = tag if direct else _tag(args.model, args.configuration) + (
        "_cathodic" if fiber_models.get(args.model).biphasic_surrogate() is not None else "")
    contacts = study.CONFIGURATIONS[args.configuration]["contacts"]
    plant_path = study.plant_path(args.model, args.configuration)

    reference = json.loads(REFERENCE.read_text())
    ceiling = reference["patients"]["all_datasets"]["ecap_at_discomfort_uv"]["median"]
    cache = HERE / "data" / f"calibration_curves_{tag}.npz"            # 6 MB, not kept in git
    features_path = HERE / "data" / f"calibration_features_{tag}.npz"  # what the posterior needs; kept in git
    start = time.perf_counter()
    features = None
    if args.reuse and cache.exists():
        curves = np.load(cache)["curves"]
    elif args.reuse and features_path.exists():
        features = np.load(features_path)["features"].astype(float)
    else:
        cells_path = HERE / "data" / f"calibration_cells_{cached}.npy"            # 35 MB, not kept in git
        tables_path = HERE / "data" / f"calibration_tables_{cached}.npy"
        if tables_path.exists():                                                  # surrogate thresholds of an earlier run
            field, (d_um, _, site) = study.fiber_model(args.model)
            tables = np.load(tables_path)
        else:
            field, d_um, site, tables = threshold_tables(args.model, contacts, direct, general)
            np.save(tables_path, tables)
            print(f"{tables.size:,} surrogate thresholds in {time.perf_counter() - start:.0f} s", flush=True)
        if not cells_path.exists():
            cells = cell_thresholds(args.model, tables, contacts=contacts, biphasic=direct, general=general)
            np.save(cells_path, cells)
            print(f"{cells[0].size:,} more for the sub-fibers, {time.perf_counter() - start:.0f} s", flush=True)
        factor = biphasic_factor(args.model, d_um) if args.pulse == "biphasic" and not direct else None
        curves = growth_curves(plant_path, tables, cells_path, field, site, d_um, args.workers, factor)
        np.savez_compressed(cache, curves=curves.astype(np.float32))
        print(f"{np.prod(curves.shape[:3]):,} growth curves in {time.perf_counter() - start:.0f} s", flush=True)
    if features is None:
        features = feature_tables(curves, ceiling)
        second_phase = ("none" if args.pulse == "cathodic" else "measured factor" if not direct
                        else "general surrogate" if general else "surrogate")
        stored = np.load(features_path) if features_path.exists() else {}
        unchanged = ("second_phase" in stored and str(stored["second_phase"]) == second_phase
                     and str(stored["pulse"]) == args.pulse
                     and np.array_equal(stored["features"], features.astype(np.float32), equal_nan=True))
        if not unchanged:                                   # a rewrite of the same table would only change its bytes
            np.savez_compressed(features_path, features=features.astype(np.float32), ceiling_uv=ceiling,
                                pw_ms=PW_GRID, steepness=STEEPNESS, dcsf_mm=DCSF_GRID, fibers=N_GRID,
                                pulse=args.pulse, second_phase=second_phase)
    saved = np.load(features_path)
    pulse = str(saved["pulse"])
    target = targets(reference)
    result = summarize(features, target, reference)
    result["pulse"] = pulse
    result["second_phase"] = str(saved["second_phase"]) if "second_phase" in saved else "measured factor"
    result["anatomy"] = anatomy()
    result["with_anatomy"] = summarize(features, target, reference, population_prior=anatomical_prior())
    result["ecap_at_discomfort_uv"] = ceiling
    result["fiber_model"], result["configuration"] = args.model, args.configuration
    result["combinations_scored"] = int(np.prod([len(PW_GRID[(PW_GRID >= 0.1 - 1e-9) & (PW_GRID <= 0.2 + 1e-9)]),
                                                 len(STEEPNESS), len(DCSF_GRID), len(DCSF_GRID), len(N_GRID)]))
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"calibration_{tag}.json").write_text(json.dumps(result, indent=2) + "\n")

    print(f"\nparameters (median, 90% interval), {args.model} fiber, {args.configuration} configuration")
    for name, row in result["parameters"].items():
        if "interval90" in row:
            print(f"  {name:<22}{row['median']:>10.3g}   {row['interval90'][0]:.3g} to {row['interval90'][1]:.3g}")
    print("  csf_change_mm         {median:>10.3g}   {low:.3g} to {high:.3g}".format(**result["parameters"]["csf_change_mm"]))
    print("fit (patients | best model | posterior median)")
    for name, row in result["fit"].items():
        print(f"  {name:<30}{row['patients']:>9.1f}{row['model_best']:>9.1f}{row['model_median']:>9.1f}   z {row['z_best']:+.2f}")
    print("predictions (median, 90% interval)")
    for name, row in result["predictions"].items():
        extra = (f"   patients {row['patients_median']} ({row['patients_range'][0]} to {row['patients_range'][1]}), "
                 f"z {row['z']:+.1f}") if "patients_median" in row else ""
        print(f"  {name:<36}{row['median']:>8.1f}   {row['low']:.1f} to {row['high']:.1f}{extra}")
    print(f"log evidence {result['log_evidence']:.2f}, best log likelihood {result['best']['log_likelihood']:.2f}")
    plot()


if __name__ == "__main__":
    main()
