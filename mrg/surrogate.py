"""A threshold surrogate for the MRG fiber in the finite-element field.

    python -m mrg.surrogate --simulate    # NEURON thresholds for training; needs NEURON
    python -m mrg.surrogate               # train and evaluate: writes mrg/results/

    python -m mrg.surrogate --simulate --biphasic                       # the same cases with the second phase
    python -m mrg.surrogate --pulse-shape                               # one network for both pulse shapes
    python -m mrg.surrogate --simulate --biphasic --fiber mrg_sensory   # the sensory variant of the fiber
    python -m mrg.surrogate --fiber mrg_sensory                         # its network
    python -m mrg.surrogate --learning-curve                            # error against the number of NEURON runs

    python -m mrg.surrogate --simulate --population [--fiber mrg_sensory]   # the calibration's own fibers
    python -m mrg.surrogate --population [--fiber mrg_sensory]              # the networks the calibration uses

Same network and training as surrogate/train.py, with one more input. In the
Sweeney fiber the field enters only through the second difference of the
potential at the nodes, the same way for every diameter, so that sequence and
the pulse width determine the threshold. In the MRG fiber the node, paranode
and internode all scale differently with diameter, so the diameter is given
to the network as well. The script also trains the network without it, to
measure how much that input matters.

Training cases are finite-element fields only: every fiber site across the
dorsal half of the cord, every posture, three electrode configurations.
Three sets are held out: random cases of the same kind, an electrode
configuration never trained on, and fiber sites never trained on.

Clinical pulses are biphasic: the stimulating phase is followed, 30 us later,
by an equal phase of the opposite sign, which raises the threshold by up to a
quarter in this fiber. --pulse-shape trains the same network on both kinds of
pulse, with the pulse shape as one more input (model_pulse_shape.pt). The
fiber_thresholds tool of the MCP server uses that network. The sensory
variant of the fiber (fiber.py) has a network for the biphasic pulse only
(model_sensory.pt).

The patients' electrode configuration is one of the held-out sets, so those
networks have never seen it. That is the right test of transfer and the
wrong network for the calibration, whose pulse-width prediction moves by
about 50 us for each 1% that thresholds at 0.1 ms are off against those at
0.2 ms. --population adds NEURON thresholds of the calibration's own
population (validation/population.py: guarded cathode, biphasic pulse,
weighted towards the most excitable fibers, which set the ECAP threshold)
and trains the networks the calibration uses (model_population.pt,
model_sensory_population.pt). Every fifth fiber of that population is kept
out of training; validation/pulse_shape.py --part surrogate checks the
pulse-width response on them against NEURON.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

import fiber_models
from fem import fields
from fem.surrogate import CONFIGURATIONS
from surrogate import fields as windows

HERE = Path(__file__).parent
DATA_PATH = HERE / "data" / "training.npz"
BIPHASIC_DATA_PATH = HERE / "data" / "training_biphasic.npz"       # the same cases with the second phase
SENSORY_DATA_PATH = HERE / "data" / "training_sensory_biphasic.npz"
POPULATION_DATA_PATHS = {"mrg": HERE / "data" / "training_population.npz",
                         "mrg_sensory": HERE / "data" / "training_population_sensory.npz"}
POPULATION_RESULTS_PATHS = {"mrg": HERE / "results" / "surrogate_population.json",
                            "mrg_sensory": HERE / "results" / "surrogate_population_sensory.json"}
POPULATION_HELD_OUT_EVERY = 5                 # every fifth fiber of the population is never trained on
POPULATION_TOP = 0.2                          # the most excitable fifth of the fibers gets half the cases
POPULATION_PW_MS = (0.08, 0.32)               # around the calibration's pulse widths (0.09 to 0.3 ms)
POPULATION_FAMILY = "guarded cathode"
MODEL_PATH = HERE / "results" / "model.pt"
PULSE_SHAPE_MODEL_PATH = fiber_models.get("mrg").pulse_shape_path   # takes the pulse shape as an input
SENSORY_MODEL_PATH = fiber_models.get("mrg_sensory").surrogate_path
RESULTS_PATH = HERE / "results" / "surrogate.json"
PULSE_SHAPE_RESULTS_PATH = HERE / "results" / "surrogate_pulse_shape.json"
SENSORY_RESULTS_PATH = HERE / "results" / "surrogate_sensory.json"
LEARNING_CURVE_PATH = HERE / "results" / "learning_curve.json"
LEARNING_CURVE_SIZES = (90, 180, 360, 720, 1440, 2880)             # NEURON thresholds trained on
LEARNING_CURVE_MEMBERS = 3
MODEL = fiber_models.get("mrg")

TRAINED_ON = ("monopolar", "bipolar, adjacent contact", "bipolar, one contact skipped")
SPLITS = {
    "id": dict(families=TRAINED_ON, held_out_sites=False),
    "unseen_configuration": dict(families=("guarded cathode",), held_out_sites=False),
    "unseen_sites": dict(families=TRAINED_ON, held_out_sites=True),
}
LABELS = {
    "test": "Held out, same distribution",
    "unseen_configuration": "Unseen electrode configuration (guarded cathode)",
    "unseen_sites": "Unseen fiber sites",
}


def held_out_sites(field):
    """Indices of the fiber sites no training case uses: every sixth site of
    the grid, which spreads them over the whole dorsal half of the cord."""
    return np.arange(3, field.n_sites, 6)


def sample_case(rng, field, split, held_out, fiber="mrg"):
    spec = SPLITS[split]
    family = spec["families"][rng.integers(len(spec["families"]))]
    d_um = rng.uniform(*MODEL.d_range)
    dcsf = rng.uniform(field.dcsf[0], field.dcsf[-1])
    allowed = held_out if spec["held_out_sites"] else np.setdiff1d(np.arange(field.n_sites), held_out)
    site = int(rng.choice(allowed))
    pw_ms = np.exp(rng.uniform(*np.log(windows.PW_MS)))
    pw_ms = max(windows.PW_STEP, round(pw_ms / windows.PW_STEP) * windows.PW_STEP)
    sign = -1.0 if (family != "monopolar" or rng.random() < 0.7) else 1.0     # monopolar: 70% cathodic
    offset = rng.uniform(-0.5, 0.5)
    phi = sign * field.potential(MODEL.node_positions(d_um, offset), site, dcsf, CONFIGURATIONS[family])
    return dict(split=split, family=family, d_um=d_um, dcsf=dcsf, site=site, pw_ms=pw_ms,
                sign=sign, offset=offset, phi=phi, model=fiber)


def simulate(out, n_id, n_ood, workers, seed=0, biphasic=False, fiber="mrg"):
    """With `biphasic` the cases are the same ones (same seed), each followed
    by an equal phase of the opposite sign after surrogate.simulate.GAP_MS.
    `fiber` is "mrg" or "mrg_sensory": the same cases again (both have the
    MRG geometry)."""
    from surrogate import simulate as neuron

    field = fields.load(fields.DORSAL_HALF_PATH)
    rng = np.random.default_rng(seed)
    held_out = held_out_sites(field)
    cases = [sample_case(rng, field, split, held_out, fiber) for split in SPLITS
             for _ in range(n_id if split == "id" else n_ood)]
    if biphasic:
        cases = [dict(case, gap_ms=neuron.GAP_MS) for case in cases]
    start = time.perf_counter()
    amps, seconds = neuron.solve_cases(cases, workers)
    keep = np.flatnonzero(np.isfinite(amps))
    print(f"{len(cases)} cases in {time.perf_counter() - start:.0f} s; {len(cases) - len(keep)} without a "
          f"threshold in [{neuron.AMP_MIN}, {neuron.AMP_MAX}] mA were dropped")
    column = lambda key: np.array([cases[i][key] for i in keep])
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, drive=windows.drive(np.stack([cases[i]["phi"] for i in keep])).astype(np.float32),
                        threshold_ma=amps[keep], sim_seconds=seconds[keep], split=column("split"),
                        family=column("family"), sign=column("sign"), d_um=column("d_um"),
                        dcsf_mm=column("dcsf"), site=column("site"), pw_ms=column("pw_ms"))
    print(f"wrote {out} ({out.stat().st_size / 1e6:.2f} MB)")


def population_held_out(n_fibers):
    """Which fibers of the calibration's population no network is trained on."""
    return np.arange(n_fibers) % POPULATION_HELD_OUT_EVERY == 0


def population_cases(fiber, n_train, n_test, seed=0):
    """Cases from the calibration's population in the patients' electrode
    configuration, biphasic pulse. Half of them from the most excitable
    fifth of the fibers (ranked by the size of the field's driving term
    times the diameter, at a middle posture), half from all of them."""
    from fem import population
    from surrogate import simulate as neuron
    field = fields.load(fields.DORSAL_HALF_PATH)
    contacts = CONFIGURATIONS[POPULATION_FAMILY]
    d_um, offset, site = population.superset(field.n_sites, model=fiber)
    middle = float(field.dcsf[len(field.dcsf) // 2])
    _, scale = windows.normalize(windows.drive(population.stimulus(field, d_um, offset, site, middle, contacts, fiber)))
    excitable = scale * d_um
    held = population_held_out(len(d_um))
    rng = np.random.default_rng(seed)
    cases = []
    for split, rows, n in (("population_train", np.flatnonzero(~held), n_train),
                           ("population_test", np.flatnonzero(held), n_test)):
        top = rows[excitable[rows] >= np.quantile(excitable[rows], 1 - POPULATION_TOP)]
        for k in range(n):
            i = int(rng.choice(top if k % 2 == 0 else rows))
            dcsf = rng.uniform(field.dcsf[0], field.dcsf[-1])
            pw_ms = np.exp(rng.uniform(*np.log(POPULATION_PW_MS)))
            pw_ms = max(windows.PW_STEP, round(pw_ms / windows.PW_STEP) * windows.PW_STEP)
            phi = population.stimulus(field, d_um[[i]], offset[[i]], site[[i]], dcsf, contacts, fiber)[0]
            cases.append(dict(split=split, family=POPULATION_FAMILY, d_um=d_um[i], dcsf=dcsf, site=int(site[i]),
                              pw_ms=pw_ms, sign=-1.0, offset=offset[i], phi=phi, model=fiber, gap_ms=neuron.GAP_MS,
                              fiber_index=i, most_excitable=bool(i in set(top.tolist()))))
    return cases


def simulate_population(fiber, n_train, n_test, workers, seed=0):
    from surrogate import simulate as neuron
    cases = population_cases(fiber, n_train, n_test, seed)
    start = time.perf_counter()
    amps, seconds = neuron.solve_cases(cases, workers)
    keep = np.flatnonzero(np.isfinite(amps))
    print(f"{len(cases)} cases in {time.perf_counter() - start:.0f} s; {len(cases) - len(keep)} dropped")
    column = lambda key: np.array([cases[i][key] for i in keep])
    out = POPULATION_DATA_PATHS[fiber]
    np.savez_compressed(out, drive=windows.drive(np.stack([cases[i]["phi"] for i in keep])).astype(np.float32),
                        threshold_ma=amps[keep], sim_seconds=seconds[keep], split=column("split"),
                        family=column("family"), sign=column("sign"), d_um=column("d_um"),
                        dcsf_mm=column("dcsf"), site=column("site"), pw_ms=column("pw_ms"),
                        fiber_index=column("fiber_index"), most_excitable=column("most_excitable"))
    print(f"wrote {out} ({out.stat().st_size / 1e6:.2f} MB)")


def make_splits(data, seed=0):
    """80/10/10 split of the in-distribution cases, plus the held-out sets."""
    from surrogate import train
    idx = np.flatnonzero(data["split"] == "id")
    np.random.default_rng(seed).shuffle(idx)
    n = len(idx) // 10
    pick = lambda ids: train.subset(data, np.isin(np.arange(len(data["y"])), ids))
    out = {"train": pick(idx[2 * n:]), "val": pick(idx[:n]), "test": pick(idx[n:2 * n])}
    for name in SPLITS:
        if name != "id":
            out[name] = train.subset(data, data["split"] == name)
    return out


def matched_splits(data, reference_splits):
    """Split another dataset of the same cases (a second pulse shape, the
    other fiber) the way `reference_splits` splits the first, so that no case
    is trained on in one form and tested on in another. Cases are matched by
    their diameter, a continuous random draw."""
    from surrogate import train
    return {name: train.subset(data, np.isin(data["d_um"], part["d_um"])) for name, part in reference_splits.items()}


def with_pulse_shape(data, biphasic):
    return dict(data, biphasic=np.full(len(data["y"]), float(biphasic)))


def join(*parts):
    """One dataset from several, with the columns all of them have."""
    keys = set(parts[0]).intersection(*parts[1:])
    return {key: np.concatenate([part[key] for part in parts]) for key in parts[0] if key in keys}


def normalization(train_set, with_diameter=True, with_pulse_shape=False):
    norm = dict(y_mean=float(train_set["y"].mean()), y_std=float(train_set["y"].std()),
                pw_mean=float(train_set["log_pw"].mean()), pw_std=float(train_set["log_pw"].std()))
    if with_diameter:
        norm["extra"] = [("d_um", float(train_set["d_um"].mean()), float(train_set["d_um"].std()))]
    if with_pulse_shape:
        norm["extra"].append(("biphasic", 0.5, 0.5))
    return norm


def _member_task(task):
    import torch
    from surrogate import train
    torch.set_num_threads(1)
    return train.train_member(*task).state_dict()


def fit(norm, train_set, val_set, members, epochs, path=None, reuse=False, quiet=False, processes=1):
    """Train an ensemble (or load the one saved at `path` with `reuse`).
    With `processes` > 1 the members train side by side; the result is the
    same, because each member is seeded on its own."""
    import torch
    from surrogate import train
    if reuse and path is not None and path.exists():
        return train.load_ensemble(path)
    start, models = time.perf_counter(), []
    if processes > 1:
        import multiprocessing as mp
        with mp.get_context("spawn").Pool(min(processes, members)) as pool:
            states = pool.map(_member_task, [(seed, norm, train_set, val_set, epochs) for seed in range(members)])
        for state in states:
            models.append(train.ThresholdNet(n_scalars=1 + len(norm.get("extra", []))).eval())
            models[-1].load_state_dict(state)
        if not quiet:
            print(f"{members} members trained ({time.perf_counter() - start:.0f} s)", flush=True)
    for seed in range(members if processes <= 1 else 0):
        models.append(train.train_member(seed, norm, train_set, val_set, epochs))
        if not quiet:
            print(f"member {seed + 1}/{members} trained ({time.perf_counter() - start:.0f} s)", flush=True)
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"norm": norm, "state_dicts": [m.state_dict() for m in models]}, path)
    return train.Ensemble(models, norm)


def score(ensemble, part):
    from surrogate import train
    pred, sigma = ensemble.predict(part)
    return dict(train.summarize(pred, part["log_thr"]), max_pct=float(train.percent_error(pred, part["log_thr"]).max()),
                median_sigma_log10=float(np.median(sigma)))


def _print_table(title, columns, rows):
    print(f"\n{title:52s}" + "".join(f"{c:>24s}" for c in columns))
    for label, cells in rows:
        print(f"{label:52s}" + "".join(f"{c['median_pct']:14.2f} % ({c['p95_pct']:5.1f})" for c in cells))


def train_default(args):
    """The network for the cathodic phase alone, with and without the diameter."""
    from surrogate import train
    data = train.load(DATA_PATH)
    splits = make_splits(data)
    ensembles = {"with_diameter": fit(normalization(splits["train"]), splits["train"], splits["val"], args.members,
                                      args.epochs, MODEL_PATH, args.reuse),
                 "without_diameter": fit(normalization(splits["train"], False), splits["train"], splits["val"],
                                         args.members, args.epochs, MODEL_PATH.with_name("model_without_diameter.pt"),
                                         args.reuse)}
    results = {"n": {name: len(d["y"]) for name, d in splits.items()},
               "neuron_s_per_threshold": float(data["sim_seconds"].mean()), "sets": {}}
    for name, label in LABELS.items():
        results["sets"][name] = {"label": label, **{key: score(e, splits[name]) for key, e in ensembles.items()}}
    start = time.perf_counter()
    ensembles["with_diameter"].predict(splits["test"])
    results["surrogate_s_per_threshold"] = (time.perf_counter() - start) / len(splits["test"]["y"])
    RESULTS_PATH.write_text(json.dumps(results, indent=2) + "\n")
    _print_table("median error (95th percentile)", ["with diameter", "without diameter"],
                 [(row["label"], [row["with_diameter"], row["without_diameter"]]) for row in results["sets"].values()])


def second_phase_effect(cathodic, biphasic):
    """How much the second phase changes the threshold in the training
    cases, in percent of the threshold without it."""
    order = lambda d: np.argsort(d["d_um"])
    a, b = cathodic["log_thr"][order(cathodic)], biphasic["log_thr"][order(biphasic)]
    first = cathodic["sign"][order(cathodic)]
    change = 100 * (10 ** (b - a) - 1)
    out = {}
    for label, rows in (("cathodic_first", first < 0), ("anodic_first", first > 0)):
        out[label] = dict(n=int(rows.sum()), median_pct=float(np.median(change[rows])),
                          low_pct=float(np.quantile(change[rows], 0.05)), high_pct=float(np.quantile(change[rows], 0.95)))
    return out


def train_pulse_shape(args):
    """One network for both pulse shapes. Compared on the held-out biphasic
    cases with the network that has only seen the cathodic phase."""
    from surrogate import train
    cathodic, biphasic = train.load(DATA_PATH), train.load(BIPHASIC_DATA_PATH)
    reference = make_splits(cathodic)
    parts = {"cathodic": {k: with_pulse_shape(v, False) for k, v in reference.items()},
             "biphasic": {k: with_pulse_shape(v, True) for k, v in matched_splits(biphasic, reference).items()}}
    train_set, val_set = (join(parts["cathodic"][k], parts["biphasic"][k]) for k in ("train", "val"))
    ensemble = fit(normalization(train_set, with_pulse_shape=True), train_set, val_set, args.members, args.epochs,
                   PULSE_SHAPE_MODEL_PATH, args.reuse)
    one_phase = train.load_ensemble(MODEL_PATH)

    both = len(np.intersect1d(cathodic["d_um"], biphasic["d_um"]))
    results = {"n": {shape: {name: len(d["y"]) for name, d in sets.items()} for shape, sets in parts.items()},
               "neuron_s_per_threshold": float(biphasic["sim_seconds"].mean()),
               "second_phase_changes_threshold": second_phase_effect(
                   train.subset(cathodic, np.isin(cathodic["d_um"], biphasic["d_um"])),
                   train.subset(biphasic, np.isin(biphasic["d_um"], cathodic["d_um"]))),
               "cases_with_both_pulse_shapes": both, "sets": {}}
    for name, label in LABELS.items():
        results["sets"][name] = {"label": label,
                                 "cathodic": score(ensemble, parts["cathodic"][name]),
                                 "biphasic": score(ensemble, parts["biphasic"][name]),
                                 # what ignoring the second phase costs: the one-phase network on biphasic cases
                                 "biphasic_ignoring_second_phase": score(one_phase, parts["biphasic"][name])}
    PULSE_SHAPE_RESULTS_PATH.write_text(json.dumps(results, indent=2) + "\n")
    effect = results["second_phase_changes_threshold"]
    print("the second phase changes the threshold by {median_pct:+.1f} % (5th to 95th percentile {low_pct:+.1f} to "
          "{high_pct:+.1f}) when the first phase is cathodic".format(**effect["cathodic_first"]))
    _print_table("median error (95th percentile)", ["cathodic", "biphasic", "biphasic, 2nd phase ignored"],
                 [(row["label"], [row["cathodic"], row["biphasic"], row["biphasic_ignoring_second_phase"]])
                  for row in results["sets"].values()])


def train_sensory(args):
    """The network for the sensory variant of the fiber, biphasic pulse."""
    from surrogate import train
    data = train.load(SENSORY_DATA_PATH)
    splits = matched_splits(data, make_splits(train.load(DATA_PATH)))
    ensemble = fit(normalization(splits["train"]), splits["train"], splits["val"], args.members, args.epochs,
                   SENSORY_MODEL_PATH, args.reuse)
    results = {"n": {name: len(d["y"]) for name, d in splits.items()},
               "neuron_s_per_threshold": float(data["sim_seconds"].mean()),
               "sets": {name: {"label": label, "biphasic": score(ensemble, splits[name])} for name, label in LABELS.items()}}
    SENSORY_RESULTS_PATH.write_text(json.dumps(results, indent=2) + "\n")
    _print_table("median error (95th percentile)", ["sensory fiber, biphasic"],
                 [(row["label"], [row["biphasic"]]) for row in results["sets"].values()])


def train_population(args):
    """The network the calibration uses: the general training set plus cases
    from the calibration's own population. Scored beside the general network
    on every held-out set, and on population fibers neither has seen."""
    from surrogate import train
    fiber = args.fiber
    model = fiber_models.get(fiber)
    reference = make_splits(train.load(DATA_PATH))
    if fiber == "mrg":                                   # both pulse shapes, the shape as an input
        cathodic = {k: with_pulse_shape(v, False) for k, v in reference.items()}
        biphasic = {k: with_pulse_shape(v, True) for k, v in matched_splits(train.load(BIPHASIC_DATA_PATH), reference).items()}
        base_train, base_val = (join(cathodic[k], biphasic[k]) for k in ("train", "val"))
        tag = lambda part: with_pulse_shape(part, True)
    else:
        biphasic = matched_splits(train.load(SENSORY_DATA_PATH), reference)
        base_train, base_val, tag = biphasic["train"], biphasic["val"], (lambda part: part)
    population = train.load(POPULATION_DATA_PATHS[fiber])
    seen = train.subset(population, population["split"] == "population_train")
    unseen = tag(train.subset(population, population["split"] == "population_test"))
    for_validation = np.random.default_rng(0).random(len(seen["y"])) < 0.1
    train_set = join(base_train, tag(train.subset(seen, ~for_validation)))
    val_set = join(base_val, tag(train.subset(seen, for_validation)))
    ensemble = fit(normalization(train_set, with_pulse_shape=fiber == "mrg"), train_set, val_set, args.members,
                   args.epochs, model.population_path, args.reuse, processes=args.processes)
    general = train.load_ensemble(model.biphasic_surrogate(general=True)[0])

    both = lambda part: {"general_network": score(general, part), "with_population_cases": score(ensemble, part)}
    excitable = train.subset(unseen, unseen["most_excitable"])
    results = {"n": {"general_training_cases": len(base_train["y"]),
                     "population_training_cases": int((~for_validation).sum()),
                     "population_fibers_never_trained_on": int(len(np.unique(unseen["fiber_index"]))),
                     "population_cases_on_those_fibers": len(unseen["y"])},
               "neuron_s_per_threshold": float(population["sim_seconds"].mean()),
               "sets": {name: {"label": label, **both(tag(biphasic[name]))} for name, label in LABELS.items()}}
    results["sets"]["population"] = {"label": "The calibration's population, fibers never trained on", **both(unseen)}
    results["sets"]["population_most_excitable"] = {"label": "The same, most excitable fifth", **both(excitable)}
    POPULATION_RESULTS_PATHS[fiber].write_text(json.dumps(results, indent=2) + "\n")
    _print_table("median error (95th percentile), biphasic pulse", ["general network", "with population cases"],
                 [(row["label"], [row["general_network"], row["with_population_cases"]])
                  for row in results["sets"].values()])


def learning_curve(args):
    """Error on the held-out sets against the number of NEURON thresholds
    the network is trained on. Every size gets the same number of gradient
    steps, the same validation set and the same test sets."""
    from surrogate import train
    data = train.load(DATA_PATH)
    splits = make_splits(data)
    full = len(splits["train"]["y"])
    order = np.random.default_rng(0).permutation(full)
    rows = []
    for size in LEARNING_CURVE_SIZES:
        part = train.subset(splits["train"], np.isin(np.arange(full), order[:size]))
        epochs = int(round(args.epochs * np.ceil(full / 256) / np.ceil(size / 256)))
        start = time.perf_counter()
        ensemble = fit(normalization(part), part, splits["val"], LEARNING_CURVE_MEMBERS, epochs, quiet=True)
        row = dict(n_train=size, neuron_hours=float(size * data["sim_seconds"].mean() / 3600), epochs=epochs,
                   **{name: score(ensemble, splits[name]) for name in LABELS})
        rows.append(row)
        print(f"{size:5d} thresholds ({row['neuron_hours']:.1f} h of NEURON): median error "
              + ", ".join(f"{row[name]['median_pct']:.2f} %" for name in LABELS)
              + f"   ({time.perf_counter() - start:.0f} s)", flush=True)
    LEARNING_CURVE_PATH.write_text(json.dumps(dict(members=LEARNING_CURVE_MEMBERS, labels=LABELS, sizes=rows), indent=2) + "\n")
    plot_learning_curve()


def plot_learning_curve(out=HERE / "results" / "learning_curve.png"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    saved = json.loads(LEARNING_CURVE_PATH.read_text())
    ink, muted, grid = "#191919", "#666666", "#e6e6e6"
    colors = {"test": "#257de0", "unseen_configuration": "#f47230", "unseen_sites": "#12996f"}
    short = {"test": "Same distribution", "unseen_configuration": "Unseen electrode configuration",
             "unseen_sites": "Unseen fiber sites"}
    sizes = np.array([row["n_train"] for row in saved["sizes"]])
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.2), sharey=True)
    for ax, (key, title) in zip(axes, (("median_pct", "Median error"), ("p95_pct", "95th percentile of the error"))):
        for name, color in colors.items():
            ax.plot(sizes, [row[name][key] for row in saved["sizes"]], color=color, lw=2, marker="o", ms=6,
                    mec="white", mew=1.5, zorder=3, label=short[name])
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks(sizes)
        ax.set_xticklabels([f"{n:,}" for n in sizes])
        ax.minorticks_off()
        ax.set_yticks([0.5, 1, 2, 5, 10])
        ax.set_yticklabels(["0.5%", "1%", "2%", "5%", "10%"])
        ax.set_ylim(0.5, 12)
        ax.set_xlabel("NEURON thresholds trained on", color=muted, fontsize=9)
        ax.set_title(title, loc="left", color=ink, fontsize=10)
        ax.grid(True, axis="y", color=grid, lw=0.8)
        ax.tick_params(colors=muted, length=0, labelsize=8.5)
        for side in ("top", "right", "left", "bottom"):
            ax.spines[side].set_visible(False)
    axes[1].legend(frameon=False, fontsize=8.5, loc="upper right", title="Held-out set", title_fontsize=8.5,
                   alignment="left", labelcolor=ink)
    fig.suptitle("A few hundred simulations set the typical error; more of them remove the large errors",
                 x=0.02, ha="left", color=ink, fontsize=11.5)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out, dpi=160, facecolor="white")
    plt.close(fig)
    print(f"wrote {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--simulate", action="store_true", help="generate the training data with NEURON")
    parser.add_argument("--biphasic", action="store_true", help="with --simulate: the same cases with a second phase")
    parser.add_argument("--fiber", choices=("mrg", "mrg_sensory"), default="mrg")
    parser.add_argument("--pulse-shape", action="store_true", help="train the network that takes the pulse shape")
    parser.add_argument("--learning-curve", action="store_true")
    parser.add_argument("--population", action="store_true",
                        help="the calibration's own population: with --simulate its NEURON thresholds, "
                             "otherwise train the network the calibration uses")
    parser.add_argument("--n-population", type=int, default=1200, help="population cases to train on")
    parser.add_argument("--n-population-test", type=int, default=300, help="cases on fibers never trained on")
    parser.add_argument("--processes", type=int, default=1, help="ensemble members trained side by side")
    parser.add_argument("--n-id", type=int, default=3600)
    parser.add_argument("--n-ood", type=int, default=300, help="cases per held-out set")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--members", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--reuse", action="store_true", help="evaluate the saved model instead of retraining")
    args = parser.parse_args()
    sensory = args.fiber == "mrg_sensory"
    if args.simulate and args.population:
        return simulate_population(args.fiber, args.n_population, args.n_population_test, args.workers)
    if args.population:
        return train_population(args)
    if args.simulate:
        if sensory and not args.biphasic:
            parser.error("the sensory variant is simulated with the biphasic pulse only: add --biphasic")
        out = SENSORY_DATA_PATH if sensory else BIPHASIC_DATA_PATH if args.biphasic else DATA_PATH
        return simulate(out, args.n_id, args.n_ood, args.workers, biphasic=args.biphasic, fiber=args.fiber)
    if args.learning_curve:
        return learning_curve(args)
    if sensory:
        return train_sensory(args)
    if args.pulse_shape:
        return train_pulse_shape(args)
    train_default(args)


if __name__ == "__main__":
    main()
