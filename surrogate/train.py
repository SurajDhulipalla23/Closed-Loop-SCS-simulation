"""Train and evaluate the activation-threshold surrogate.

    python -m surrogate.train

Reads surrogate/data/*.npz (no NEURON needed) and writes metrics.json, the
trained ensemble and three figures to surrogate/results/.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
from sklearn.ensemble import HistGradientBoostingRegressor
from torch import nn

from surrogate import fields

HERE = Path(__file__).parent
SPLIT_LABELS = {
    "id_test": "Held out, same distribution",
    "ood_tripolar": "Unseen configuration (tripolar)",
    "ood_far": "Unseen distance (12–16 mm)",
    "ood_diameter": "Unseen diameter (12–16 µm)",
}
METHODS = {"cnn": "CNN ensemble", "gbm": "Boosted trees on hand features",
           "af": "Activating-function rule"}


# --- data ------------------------------------------------------------------

def load(path):
    """Model inputs and targets from a dataset file. All targets are log10."""
    raw = np.load(path)
    drive = raw["drive"].astype(np.float64)
    shape, scale = fields.normalize(drive)
    data = dict(
        drive=drive, shape=shape, scale=scale,
        log_pw=np.log10(raw["pw_ms"]),
        log_thr=np.log10(raw["threshold_ma"]),
    )
    data["y"] = data["log_thr"] + np.log10(scale)      # scale-free target
    for key in raw.files:
        if key not in data and key != "drive":
            data[key] = raw[key]
    return data


def subset(data, mask):
    return {k: v[mask] for k, v in data.items()}


def make_splits(data, seed=0):
    """80/10/10 split of the in-distribution cases, plus the held-out families."""
    idx = np.flatnonzero(data["split"] == "id")
    np.random.default_rng(seed).shuffle(idx)
    n_val = n_test = len(idx) // 10
    pick = lambda ids: subset(data, np.isin(np.arange(len(data["y"])), ids))
    splits = {"train": pick(idx[n_val + n_test:]), "val": pick(idx[:n_val]),
              "id_test": pick(idx[n_val:n_val + n_test])}
    for name in SPLIT_LABELS:
        if name != "id_test":
            splits[name] = subset(data, data["split"] == name)
    return splits


# --- CNN surrogate ---------------------------------------------------------

class ThresholdNet(nn.Module):
    """1D CNN over the normalized drive along the fiber, plus the pulse width
    and any further scalar inputs (the MRG fiber model also needs the fiber
    diameter: mrg/surrogate.py)."""

    def __init__(self, width=64, n_scalars=1):
        super().__init__()
        layers, channels = [], 1
        for _ in range(4):
            layers += [nn.Conv1d(channels, width, 5, padding=2), nn.GELU()]
            channels = width
        self.conv = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.Linear(2 * width + n_scalars, 128), nn.GELU(),
                                  nn.Linear(128, 64), nn.GELU(), nn.Linear(64, 1))

    def forward(self, shape, scalars):
        feat = self.conv(shape[:, None])
        scalars = scalars[:, None] if scalars.dim() == 1 else scalars
        pooled = torch.cat([feat.amax(-1), feat.mean(-1), scalars], dim=1)
        return self.head(pooled).squeeze(1)


class Ensemble:
    """Deep ensemble. Predictions are averaged over both fiber orientations
    (reversing the fiber cannot change its threshold) and over members; the
    spread across members is the uncertainty estimate."""

    def __init__(self, models, norm):
        self.models, self.norm = models, norm

    def tensors(self, data):
        n = self.norm
        scalars = [(data["log_pw"] - n["pw_mean"]) / n["pw_std"]]
        scalars += [(data[key] - mean) / std for key, mean, std in n.get("extra", [])]
        return (torch.tensor(data["shape"], dtype=torch.float32),
                torch.tensor(np.stack(scalars, axis=1), dtype=torch.float32))

    @torch.no_grad()
    def predict(self, data):
        """Returns (log10 threshold [mA], ensemble std in log10 units)."""
        shape, log_pw = self.tensors(data)
        preds = torch.stack([0.5 * (m(shape, log_pw) + m(shape.flip(1), log_pw))
                             for m in self.models]).numpy()
        y = preds * self.norm["y_std"] + self.norm["y_mean"]
        return y.mean(0) - np.log10(data["scale"]), y.std(0)


def load_ensemble(path=HERE / "results" / "model.pt"):
    """The trained ensemble saved by a previous run."""
    saved = torch.load(path)
    models = []
    for state in saved["state_dicts"]:
        models.append(ThresholdNet(n_scalars=1 + len(saved["norm"].get("extra", []))).eval())
        models[-1].load_state_dict(state)
    return Ensemble(models, saved["norm"])


def train_member(seed, norm, train, val, epochs, batch=256):
    torch.manual_seed(seed)
    model = ThresholdNet(n_scalars=1 + len(norm.get("extra", [])))
    helper = Ensemble([model], norm)
    x, pw = helper.tensors(train)
    y = torch.tensor((train["y"] - norm["y_mean"]) / norm["y_std"], dtype=torch.float32)
    steps = epochs * int(np.ceil(len(y) / batch))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=steps)

    best, best_state = np.inf, None
    for _ in range(epochs):
        model.train()
        for ids in torch.randperm(len(y)).split(batch):
            xb = x[ids]
            flip = torch.rand(len(ids)) < 0.5
            xb = torch.where(flip[:, None], xb.flip(1), xb)
            loss = nn.functional.mse_loss(model(xb, pw[ids]), y[ids])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        model.eval()
        val_err = float(np.mean((helper.predict(val)[0] - val["log_thr"]) ** 2))
        if val_err < best:
            best, best_state = val_err, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model.eval()


# --- baselines -------------------------------------------------------------

def hand_features(data):
    """Summary features of the drive profile, relative to its depolarizing peak."""
    drive = data["drive"]
    peak_value = drive.max(axis=1)
    g = drive / peak_value[:, None]
    peak, rows, last = g.argmax(axis=1), np.arange(len(g)), g.shape[1] - 1
    around = lambda k: 0.5 * (g[rows, np.clip(peak + k, 0, last)] + g[rows, np.clip(peak - k, 0, last)])
    feats = np.column_stack([
        data["log_pw"], around(1), around(2), around(3), g.min(axis=1),
        np.clip(g, 0, None).sum(axis=1), np.clip(g, None, 0).sum(axis=1), (g > 0.5).sum(axis=1),
    ])
    return feats, np.log10(peak_value)


class ActivatingFunctionRule:
    """threshold = c * PW^b / (peak depolarizing drive): the classical heuristic."""

    def fit(self, data):
        feats, log_peak = hand_features(data)
        design = np.column_stack([np.ones(len(feats)), feats[:, 0]])
        self.coef, *_ = np.linalg.lstsq(design, data["log_thr"] + log_peak, rcond=None)
        return self

    def predict(self, data):
        feats, log_peak = hand_features(data)
        return self.coef[0] + self.coef[1] * feats[:, 0] - log_peak


class BoostedTrees:
    def fit(self, data):
        feats, log_peak = hand_features(data)
        self.model = HistGradientBoostingRegressor(max_iter=600, learning_rate=0.05, random_state=0)
        self.model.fit(feats, data["log_thr"] + log_peak)
        return self

    def predict(self, data):
        feats, log_peak = hand_features(data)
        return self.model.predict(feats) - log_peak


# --- evaluation ------------------------------------------------------------

def percent_error(pred_log, true_log):
    return 100 * np.abs(10 ** (pred_log - true_log) - 1)


def summarize(pred_log, true_log):
    err = percent_error(pred_log, true_log)
    ss_res = np.sum((pred_log - true_log) ** 2)
    ss_tot = np.sum((true_log - true_log.mean()) ** 2)
    return dict(median_pct=float(np.median(err)), mean_pct=float(err.mean()),
                p95_pct=float(np.percentile(err, 95)), r2_log=float(1 - ss_res / ss_tot))


def recruitment_curves(ensemble, path, amps):
    """Fraction of each posture's fibers recruited vs amplitude: NEURON and surrogate."""
    data = load(path)
    pred = 10 ** ensemble.predict(data)[0]
    true = 10 ** data["log_thr"]
    out = {}
    for condition in ("far", "near"):
        m = data["condition"] == condition
        frac = lambda thr: np.array([(thr[m] <= a).mean() for a in amps])
        neuron, surrogate = frac(true), frac(pred)
        out[condition] = dict(
            neuron=neuron, surrogate=surrogate,
            at_6ma_neuron=float((true[m] <= 6).mean()), at_6ma_surrogate=float((pred[m] <= 6).mean()),
            max_gap=float(np.abs(neuron - surrogate).max()),
            median_pct=float(np.median(percent_error(np.log10(pred[m]), np.log10(true[m])))),
        )
    return out


# --- figures ---------------------------------------------------------------

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
SERIES = {"cnn": "#257de0", "gbm": "#f47230", "af": "#00b894"}   # fixed categorical order


plain_number = FuncFormatter(lambda v, _: f"{v:g}")
percent = lambda v: f"{v:.2f}%" if v < 1 else f"{v:.1f}%"


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRID)
    ax.tick_params(colors=MUTED, length=0)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.xaxis.label.set_color(MUTED)
    ax.yaxis.label.set_color(MUTED)
    ax.title.set_color(INK)


def plot_errors(metrics, path, plt):
    fig, ax = plt.subplots(figsize=(8, 3.6))
    names = list(SPLIT_LABELS)
    for row, split in enumerate(names):
        values = [metrics["splits"][split][m]["median_pct"] for m in METHODS]
        ax.plot([min(values), max(values)], [row, row], color=GRID, linewidth=2, zorder=1)
        for method in METHODS:
            v = metrics["splits"][split][method]["median_pct"]
            ax.scatter(v, row, s=90, color=SERIES[method], edgecolor="white", linewidth=1.5,
                       zorder=3, label=METHODS[method] if row == 0 else None)
        cnn = metrics["splits"][split]["cnn"]["median_pct"]
        ax.annotate(percent(cnn), (cnn, row), xytext=(0, 10), textcoords="offset points",
                    ha="center", color=INK, fontsize=9)
    ax.set_xscale("log")
    ax.set_yticks(range(len(names)), [SPLIT_LABELS[n] for n in names])
    ax.invert_yaxis()
    ax.set_ylim(len(names) - 0.5, -0.7)
    ax.set_xlabel("Median error in predicted threshold (%, log scale)")
    ax.set_title("Threshold error against NEURON", loc="left", fontsize=11)
    style(ax)
    ax.grid(False, axis="y")
    ax.tick_params(axis="y", colors=INK)
    ax.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.12), ncol=3, frameon=False,
              fontsize=9, labelcolor=MUTED, handletextpad=0.2, columnspacing=1.5)
    ax.xaxis.set_major_formatter(plain_number)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_parity(splits, preds, metrics, path, plt):
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.4))
    for ax, split in zip(axes, SPLIT_LABELS):
        true, pred = 10 ** splits[split]["log_thr"], 10 ** preds[split]
        lims = [min(true.min(), pred.min()) * 0.8, max(true.max(), pred.max()) * 1.25]
        ax.plot(lims, lims, color=MUTED, linewidth=1, zorder=1)
        ax.scatter(true, pred, s=9, color=SERIES["cnn"], alpha=0.35, linewidths=0, zorder=2)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(lims)
        ax.set_ylim(lims)
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_locator(LogLocator(subs=(1, 3)))
            axis.set_major_formatter(plain_number)
            axis.set_minor_formatter(NullFormatter())
        ax.set_title(f"{SPLIT_LABELS[split]}\nmedian error "
                     f"{percent(metrics['splits'][split]['cnn']['median_pct'])}", fontsize=9, loc="left")
        ax.set_xlabel("NEURON threshold (mA)")
        style(ax)
    axes[0].set_ylabel("Surrogate threshold (mA)")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_recruitment(curves, amps, path, plt):
    fig, ax = plt.subplots(figsize=(7, 3.8))
    colors = {"near": "#257de0", "far": "#f47230"}
    for condition, label in (("near", "Near posture (3–4 mm)"), ("far", "Far posture (4.5–5.5 mm)")):
        c = curves[condition]
        ax.plot(amps, 100 * c["neuron"], color=colors[condition], linewidth=2)
        ax.plot(amps, 100 * c["surrogate"], color=INK, linewidth=1.2, linestyle=(0, (4, 3)))
        level = 0.6 if condition == "near" else 0.35     # label to the right of each curve
        x = amps[np.argmin(np.abs(c["neuron"] - level))]
        ax.annotate(label, (x, 100 * level), xytext=(10, 0), textcoords="offset points",
                    ha="left", va="center", color=INK, fontsize=9)
    ax.axvline(6, color=MUTED, linewidth=1, linestyle=":")
    ax.annotate("6 mA", (6, 103), ha="center", va="bottom", color=MUTED, fontsize=9)
    ax.plot([], [], color=MUTED, linewidth=2, label="NEURON")
    ax.plot([], [], color=INK, linewidth=1.2, linestyle=(0, (4, 3)), label="Surrogate")
    ax.set_xlabel("Stimulus amplitude (mA, cathodic)")
    ax.set_ylabel("Fibers recruited (%)")
    ax.set_ylim(-2, 112)
    ax.set_xlim(amps[0], amps[-1])
    ax.set_title("Recruitment curves of the two postures", loc="left", fontsize=11)
    style(ax)
    ax.legend(loc="lower right", frameon=False, fontsize=9, labelcolor=MUTED)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


# --- main ------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data", type=Path, default=HERE / "data" / "thresholds.npz")
    parser.add_argument("--recruitment", type=Path, default=HERE / "data" / "recruitment.npz")
    parser.add_argument("--out", type=Path, default=HERE / "results")
    parser.add_argument("--members", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--reuse", action="store_true",
                        help="evaluate the saved results/model.pt instead of retraining")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    data = load(args.data)
    splits = make_splits(data)
    train, val = splits["train"], splits["val"]
    norm = dict(y_mean=float(train["y"].mean()), y_std=float(train["y"].std()),
                pw_mean=float(train["log_pw"].mean()), pw_std=float(train["log_pw"].std()))

    if args.reuse:
        ensemble = load_ensemble(args.out / "model.pt")
    else:
        start = time.perf_counter()
        models = []
        for seed in range(args.members):
            models.append(train_member(seed, norm, train, val, args.epochs))
            print(f"member {seed + 1}/{args.members} trained ({time.perf_counter() - start:.0f} s)", flush=True)
        torch.save({"norm": norm, "state_dicts": [m.state_dict() for m in models]}, args.out / "model.pt")
        ensemble = Ensemble(models, norm)

    baselines = {"gbm": BoostedTrees().fit(train), "af": ActivatingFunctionRule().fit(train)}

    metrics = {"n": {k: len(v["y"]) for k, v in splits.items()}, "splits": {}}
    preds, sigmas = {}, {}
    for split in SPLIT_LABELS:
        d = splits[split]
        preds[split], sigmas[split] = ensemble.predict(d)
        metrics["splits"][split] = {"cnn": summarize(preds[split], d["log_thr"])}
        for name, model in baselines.items():
            metrics["splits"][split][name] = summarize(model.predict(d), d["log_thr"])

    # does the ensemble spread flag the cases it gets wrong?
    all_sigma = np.concatenate([sigmas[s] for s in SPLIT_LABELS])
    all_err = np.concatenate([percent_error(preds[s], splits[s]["log_thr"]) for s in SPLIT_LABELS])
    metrics["uncertainty"] = {
        "spearman_sigma_vs_error": float(spearmanr(all_sigma, all_err)[0]),
        "median_sigma_log10": {s: float(np.median(sigmas[s])) for s in SPLIT_LABELS},
    }

    # speed: one NEURON threshold search vs one surrogate prediction (both on CPU)
    test = splits["id_test"]
    start = time.perf_counter()
    for _ in range(5):
        ensemble.predict(test)
    surrogate_s = (time.perf_counter() - start) / 5 / len(test["y"])
    neuron_s = float(data["sim_seconds"].mean())
    metrics["speed"] = {"neuron_s_per_threshold": neuron_s, "surrogate_s_per_threshold": surrogate_s,
                        "speedup": neuron_s / surrogate_s}

    amps = np.linspace(0, 12, 241)
    curves = recruitment_curves(ensemble, args.recruitment, amps)
    metrics["recruitment"] = {c: {k: v for k, v in r.items() if not isinstance(v, np.ndarray)}
                              for c, r in curves.items()}

    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plot_errors(metrics, args.out / "errors.png", plt)
    plot_parity(splits, preds, metrics, args.out / "parity.png", plt)
    plot_recruitment(curves, amps, args.out / "recruitment.png", plt)

    print(f"\n{'split':32s}" + "".join(f"{METHODS[m]:>34s}" for m in METHODS))
    for split, label in SPLIT_LABELS.items():
        row = metrics["splits"][split]
        print(f"{label:32s}" + "".join(
            f"{row[m]['median_pct']:>20.2f} % (p95 {row[m]['p95_pct']:6.1f})" for m in METHODS))
    print(json.dumps({k: metrics[k] for k in ("uncertainty", "speed", "recruitment")}, indent=2))


if __name__ == "__main__":
    main()
