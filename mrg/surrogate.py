"""A threshold surrogate for the MRG fiber in the finite-element field.

    python -m mrg.surrogate --simulate    # NEURON thresholds for training; needs NEURON
    python -m mrg.surrogate               # train and evaluate: writes mrg/results/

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
MODEL_PATH = HERE / "results" / "model.pt"
RESULTS_PATH = HERE / "results" / "surrogate.json"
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


def sample_case(rng, field, split, held_out):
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
                sign=sign, offset=offset, phi=phi, model="mrg")


def simulate(out, n_id, n_ood, workers, seed=0):
    from surrogate import simulate as neuron

    field = fields.load(fields.DORSAL_HALF_PATH)
    rng = np.random.default_rng(seed)
    held_out = held_out_sites(field)
    cases = [sample_case(rng, field, split, held_out) for split in SPLITS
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


def normalization(train_set, with_diameter=True):
    norm = dict(y_mean=float(train_set["y"].mean()), y_std=float(train_set["y"].std()),
                pw_mean=float(train_set["log_pw"].mean()), pw_std=float(train_set["log_pw"].std()))
    if with_diameter:
        norm["extra"] = [("d_um", float(train_set["d_um"].mean()), float(train_set["d_um"].std()))]
    return norm


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--simulate", action="store_true", help="generate the training data with NEURON")
    parser.add_argument("--n-id", type=int, default=3600)
    parser.add_argument("--n-ood", type=int, default=300, help="cases per held-out set")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--members", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--reuse", action="store_true", help="evaluate the saved model instead of retraining")
    args = parser.parse_args()
    if args.simulate:
        return simulate(DATA_PATH, args.n_id, args.n_ood, args.workers)

    import torch
    from surrogate import train

    data = train.load(DATA_PATH)
    splits = make_splits(data)

    def fit(with_diameter, path):
        norm = normalization(splits["train"], with_diameter)
        if args.reuse and path.exists():
            return train.load_ensemble(path)
        start, models = time.perf_counter(), []
        for seed in range(args.members):
            models.append(train.train_member(seed, norm, splits["train"], splits["val"], args.epochs))
            print(f"member {seed + 1}/{args.members} trained ({time.perf_counter() - start:.0f} s)", flush=True)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"norm": norm, "state_dicts": [m.state_dict() for m in models]}, path)
        return train.Ensemble(models, norm)

    ensembles = {"with_diameter": fit(True, MODEL_PATH),
                 "without_diameter": fit(False, MODEL_PATH.with_name("model_without_diameter.pt"))}
    results = {"n": {name: len(d["y"]) for name, d in splits.items()},
               "neuron_s_per_threshold": float(data["sim_seconds"].mean()), "sets": {}}
    for name, label in LABELS.items():
        d = splits[name]
        results["sets"][name] = {"label": label}
        for key, ensemble in ensembles.items():
            pred, sigma = ensemble.predict(d)
            results["sets"][name][key] = dict(train.summarize(pred, d["log_thr"]),
                                              max_pct=float(train.percent_error(pred, d["log_thr"]).max()),
                                              median_sigma_log10=float(np.median(sigma)))
    start = time.perf_counter()
    ensembles["with_diameter"].predict(splits["test"])
    results["surrogate_s_per_threshold"] = (time.perf_counter() - start) / len(splits["test"]["y"])
    RESULTS_PATH.write_text(json.dumps(results, indent=2) + "\n")

    print(f"\n{'median error (95th percentile)':52s}{'with diameter':>22s}{'without diameter':>22s}")
    for name, row in results["sets"].items():
        cell = lambda k: f"{row[k]['median_pct']:7.2f} % ({row[k]['p95_pct']:5.1f})"
        print(f"{row['label']:52s}{cell('with_diameter'):>22s}{cell('without_diameter'):>22s}")


if __name__ == "__main__":
    main()
