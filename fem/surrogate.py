"""Extend the threshold surrogate to finite-element fields.

    python -m fem.surrogate --simulate    # NEURON thresholds for training: about 10 minutes
    python -m fem.surrogate               # train and evaluate: writes fem/results/

The surrogate in surrogate/ was trained on point sources in a uniform medium.
This script measures how it does on finite-element fields it has never seen,
then trains the same network on both kinds of field and measures again, on
held-out finite-element cases and on the original test sets.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from fem import fields, population, thresholds
from surrogate import fields as windows

HERE = Path(__file__).parent
DATA_PATH = HERE / "data" / "training.npz"
MODEL_PATH = HERE / "results" / "model.pt"
RESULTS_PATH = HERE / "results" / "surrogate.json"

# Electrode configurations as (offset along the lead [mm], fraction of the
# current); the contact at 0 is the cathode.
P = fields.CONTACT_PITCH
CONFIGURATIONS = {
    "monopolar": ((0.0, 1.0),),
    "bipolar, adjacent contact": ((0.0, 1.0), (P, -1.0)),
    "bipolar, one contact skipped": ((0.0, 1.0), (2 * P, -1.0)),
    "guarded cathode": ((0.0, 1.0), (-P, -0.5), (P, -0.5)),
}
SPLITS = {
    "id":           dict(families=("monopolar", "bipolar, adjacent contact", "bipolar, one contact skipped"), d_um=(6, 12)),
    "fem_guarded":  dict(families=("guarded cathode",), d_um=(6, 12)),
    "fem_diameter": dict(families=("monopolar", "bipolar, adjacent contact", "bipolar, one contact skipped"), d_um=(12, 16)),
}
LABELS = {
    "id_test": "Point sources: held out, same distribution",
    "ood_tripolar": "Point sources: unseen configuration",
    "ood_far": "Point sources: unseen distance (12–16 mm)",
    "ood_diameter": "Point sources: unseen diameter",
    "fem_test": "Finite element: held out, same distribution",
    "fem_guarded": "Finite element: unseen configuration (guarded cathode)",
    "fem_diameter": "Finite element: unseen diameter (12–16 µm)",
    "fem_population": "Finite element: the 300-fiber population, three postures",
}


def sample_case(rng, field, split):
    spec = SPLITS[split]
    family = spec["families"][rng.integers(len(spec["families"]))]
    d_um = rng.uniform(*spec["d_um"])
    dcsf = rng.uniform(field.dcsf[0], field.dcsf[-1])
    site = int(rng.integers(field.n_sites))
    pw_ms = np.exp(rng.uniform(*np.log(windows.PW_MS)))
    pw_ms = max(windows.PW_STEP, round(pw_ms / windows.PW_STEP) * windows.PW_STEP)
    sign = -1.0 if (family != "monopolar" or rng.random() < 0.7) else 1.0     # monopolar: 70% cathodic
    offset = rng.uniform(-0.5, 0.5)
    phi = sign * field.potential(windows.node_positions(d_um, offset), site, dcsf, CONFIGURATIONS[family])
    return dict(split=split, family=family, d_um=d_um, dcsf=dcsf, site=site, pw_ms=pw_ms,
                sign=sign, offset=offset, phi=phi)


def simulate(out, n_id, n_ood, workers, seed=0):
    from surrogate import simulate as neuron

    field = fields.load()
    rng = np.random.default_rng(seed)
    cases = [sample_case(rng, field, split) for split in SPLITS
             for _ in range(n_id if split == "id" else n_ood)]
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


def fem_splits(data, seed=0):
    """80/10/10 split of the in-distribution finite-element cases, plus the held-out sets."""
    from surrogate import train
    idx = np.flatnonzero(data["split"] == "id")
    np.random.default_rng(seed).shuffle(idx)
    n = len(idx) // 10
    pick = lambda ids: train.subset(data, np.isin(np.arange(len(data["y"])), ids))
    out = {"train": pick(idx[2 * n:]), "val": pick(idx[:n]), "fem_test": pick(idx[n:2 * n])}
    for name in SPLITS:
        if name != "id":
            out[name] = train.subset(data, data["split"] == name)
    return out


def population_set():
    """The 300-fiber population in three postures, with its NEURON thresholds."""
    field = fields.load()
    saved = np.load(thresholds.DATA_PATH)
    phi = np.stack([case["phi"] for dcsf in thresholds.POSTURES for case in population.cases(field, dcsf)])
    shape, scale = windows.normalize(windows.drive(phi))
    return dict(shape=shape, scale=scale, log_pw=np.full(len(phi), np.log10(population.PW_MS)),
                log_thr=np.log10(saved["threshold_ma"]))


def join(*sets):
    keys = ("shape", "scale", "log_pw", "log_thr", "y")
    return {k: np.concatenate([s[k] for s in sets]) for k in keys}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--simulate", action="store_true", help="generate the training data with NEURON")
    parser.add_argument("--n-id", type=int, default=3000)
    parser.add_argument("--n-ood", type=int, default=500, help="cases per held-out set")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--members", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--reuse", action="store_true", help="evaluate the saved model instead of retraining")
    args = parser.parse_args()
    if args.simulate:
        return simulate(DATA_PATH, args.n_id, args.n_ood, args.workers)

    import torch
    from surrogate import train

    point = train.make_splits(train.load(train.HERE / "data" / "thresholds.npz"))
    fem = fem_splits(train.load(DATA_PATH))
    together, val = join(point["train"], fem["train"]), join(point["val"], fem["val"])
    norm = dict(y_mean=float(together["y"].mean()), y_std=float(together["y"].std()),
                pw_mean=float(together["log_pw"].mean()), pw_std=float(together["log_pw"].std()))

    if args.reuse:
        retrained = train.load_ensemble(MODEL_PATH)
    else:
        start, models = time.perf_counter(), []
        for seed in range(args.members):
            models.append(train.train_member(seed, norm, together, val, args.epochs))
            print(f"member {seed + 1}/{args.members} trained ({time.perf_counter() - start:.0f} s)", flush=True)
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"norm": norm, "state_dicts": [m.state_dict() for m in models]}, MODEL_PATH)
        retrained = train.Ensemble(models, norm)

    tests = {name: point[name] for name in ("id_test", "ood_tripolar", "ood_far", "ood_diameter")}
    tests.update({name: fem[name] for name in ("fem_test", "fem_guarded", "fem_diameter")})
    tests["fem_population"] = population_set()
    ensembles = {"point_sources_only": train.load_ensemble(), "both_field_types": retrained}

    results = {"n": {"point_source_train": len(point["train"]["y"]), "finite_element_train": len(fem["train"]["y"]),
                     **{name: len(d["log_thr"]) for name, d in tests.items()}},
               "sets": {}}
    for name, d in tests.items():
        results["sets"][name] = {"label": LABELS[name]}
        for key, ensemble in ensembles.items():
            pred, sigma = ensemble.predict(d)
            results["sets"][name][key] = dict(train.summarize(pred, d["log_thr"]),
                                              max_pct=float(train.percent_error(pred, d["log_thr"]).max()),
                                              median_sigma_log10=float(np.median(sigma)))
    RESULTS_PATH.write_text(json.dumps(results, indent=2) + "\n")

    print(f"\n{'median error (95th percentile)':58s}{'point sources only':>24s}{'both field types':>24s}")
    for name, row in results["sets"].items():
        cell = lambda k: f"{row[k]['median_pct']:7.2f} % ({row[k]['p95_pct']:5.1f})"
        print(f"{row['label']:58s}{cell('point_sources_only'):>24s}{cell('both_field_types'):>24s}")


if __name__ == "__main__":
    main()
