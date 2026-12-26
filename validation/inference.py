"""Neural posterior estimation for the calibration, checked against the grid.

    python -m validation.inference [--model mrg]     # ten minutes, no NEURON; default: the calibrated fiber
    python -m validation.inference --plot

validation/calibrate.py finds the parameters consistent with the patient
statistics by scoring every point of a grid. That is exact, and only possible
because there are five parameters. This script asks whether a method that
scales past five would have given the same answer, and what it adds.

The method is flow matching posterior estimation (Wildberger et al. 2023): a
network is trained on simulated (parameters, observation) pairs to transport
noise to the parameters that could have produced an observation. Nothing
about the likelihood is given to it. After training it returns the posterior
for any observation in a fraction of a second: here, any patient's ECAP
threshold and growth rate in two postures.

Three posteriors are compared for the published patient medians:

- the grid of calibrate.py;
- a reference by importance sampling: 20 million draws from the prior,
  weighted by the likelihood. It uses the same continuous simulator as the
  network (the grid's feature table, interpolated), so the two should agree
  exactly;
- the network.

Then the check that needs no reference: for a thousand synthetic patients
drawn from the prior, the true parameters should fall inside the network's
x% interval x% of the time.

The simulator is the stored feature table (data/calibration_features_*.npz),
so this needs neither NEURON nor the surrogate.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from validation import calibrate

HERE = Path(__file__).parent
RESULTS = HERE / "results"
PARAMETERS = ("pulse_width_ms", "steepness_per_um", "csf_seated_mm", "csf_lying_mm", "fibers")
LABELS = {"pulse_width_ms": "Pulse width [ms]", "steepness_per_um": "Steepness of the diameter\ndistribution [1/µm]",
          "csf_seated_mm": "CSF, seated [mm]", "csf_lying_mm": "CSF, lying [mm]", "fibers": "Fibers (thousands)",
          "csf_change_mm": "CSF thinning on lying down [mm]"}
OBSERVED = ("ecap_threshold_seated_ma", "growth_rate_seated_uv_per_ma", "ecap_threshold_change", "growth_rate_change")
SIMULATIONS = 100_000
BUDGETS = (1_000, 3_000, 10_000, 30_000, 100_000)       # simulations, for the learning curve
REFERENCE_DRAWS = 20_000_000
SYNTHETIC_PATIENTS = 1_000
LEVELS = np.round(np.arange(0.1, 0.91, 0.1), 1)
POSTERIOR_SAMPLES = 20_000
AVERAGING = 0.999                # decay of the running average of the network's weights


# --- the simulator -------------------------------------------------------------

class Simulator:
    """Parameters -> the four numbers measured in a patient, with the
    measurement noise of the published medians. Parameters are rows of
    (pulse width, steepness, CSF seated, CSF lying, fibers)."""

    def __init__(self, model="mrg", configuration=calibrate.CONFIGURATION):
        tag = calibrate._tag(model, configuration)
        saved = np.load(HERE / "data" / f"calibration_features_{tag}.npz")
        from scipy.interpolate import RegularGridInterpolator
        with np.errstate(divide="ignore"):
            table = np.log(saved["features"][..., :2].astype(float))          # log threshold, log growth rate
        table[~np.isfinite(table)] = np.nan
        self.axes = (saved["pw_ms"], saved["steepness"], saved["dcsf_mm"], np.log(saved["fibers"]))
        self._features = RegularGridInterpolator(self.axes, table, bounds_error=True)
        reference = json.loads(calibrate.REFERENCE.read_text())
        target = calibrate.targets(reference)
        self.observed = np.array([target[name][0] for name in OBSERVED])
        self.noise = np.array([target[name][1] for name in OBSERVED])
        self.low = np.array([calibrate.PW_RECORDED[0], self.axes[1][0], self.axes[2][0], self.axes[2][0], self.axes[3][0]])
        self.high = np.array([calibrate.PW_RECORDED[1], self.axes[1][-1], self.axes[2][-1], self.axes[2][-1],
                              self.axes[3][-1]])

    def prior(self, n, rng):
        """Flat over the recorded pulse widths, the steepness, CSF thicknesses
        with lying thinner than seated, and the logarithm of the fiber
        count: the prior of calibrate.posterior, without the grid."""
        theta = rng.uniform(self.low, self.high, (n, 5))
        theta[:, 2], theta[:, 3] = theta[:, 2:4].max(axis=1), theta[:, 2:4].min(axis=1)
        theta[:, 4] = np.exp(theta[:, 4])
        return theta

    def features(self, theta):
        """The four numbers without noise; nan where the ECAP never reaches
        the patients' ECAP at discomfort."""
        log_n = np.log(theta[:, 4])
        seated = self._features(np.column_stack([theta[:, 0], theta[:, 1], theta[:, 2], log_n]))
        lying = self._features(np.column_stack([theta[:, 0], theta[:, 1], theta[:, 3], log_n]))
        return np.column_stack([seated, lying - seated])

    def simulate(self, n, rng):
        """n (parameters, observation) pairs from the prior. Parameters whose
        ECAP never reaches the ceiling are drawn again."""
        theta, x = np.empty((0, 5)), np.empty((0, 4))
        while len(theta) < n:
            more = self.prior(2 * (n - len(theta)) + 16, rng)
            f = self.features(more)
            keep = np.isfinite(f).all(axis=1)
            theta, x = np.vstack([theta, more[keep]]), np.vstack([x, f[keep]])
        theta, x = theta[:n], x[:n]
        return theta, x + self.noise * rng.standard_normal(x.shape)

    def chronaxie_us(self, theta):
        """Chronaxie of the seated ECAP threshold for each parameter set (a
        prediction: no pulse-width data is fitted)."""
        log_n = np.log(theta[:, 4])
        threshold = np.stack([np.exp(self._features(np.column_stack(
            [np.full(len(theta), pw), theta[:, 1], theta[:, 2], log_n]))[:, 0]) for pw in self.axes[0]], axis=1)
        slope, intercept = np.polyfit(self.axes[0], (threshold * self.axes[0]).T, 1)
        return 1e3 * intercept / slope

    # the network works on parameters mapped to the whole real line
    def to_unbounded(self, theta):
        unit = self._unit(theta)
        return np.log(unit) - np.log1p(-unit)

    def from_unbounded(self, u):
        unit = 1 / (1 + np.exp(-u))
        theta = self.low + (self.high - self.low) * unit
        theta[:, 3] = self.low[3] + (theta[:, 2] - self.low[3]) * unit[:, 3]      # lying, as a fraction of seated
        theta[:, 4] = np.exp(theta[:, 4])
        return theta

    def _unit(self, theta):
        value = theta.astype(float).copy()
        value[:, 4] = np.log(value[:, 4])
        unit = (value - self.low) / (self.high - self.low)
        unit[:, 3] = (theta[:, 3] - self.low[3]) / (theta[:, 2] - self.low[3])
        return np.clip(unit, 1e-6, 1 - 1e-6)


# --- the reference: importance sampling ----------------------------------------

class Reference:
    """A bank of prior draws with their noiseless features. The posterior for
    any observation is the bank reweighted by the likelihood."""

    def __init__(self, simulator, draws, seed=1, chunk=1_000_000):
        rng = np.random.default_rng(seed)
        theta, features = [], []
        for start in range(0, draws, chunk):
            part = simulator.prior(min(chunk, draws - start), rng)
            f = simulator.features(part)
            keep = np.isfinite(f).all(axis=1)
            theta.append(part[keep].astype(np.float32))
            features.append(f[keep].astype(np.float32))
        self.theta, self.features = np.concatenate(theta), np.concatenate(features)
        self.noise, self.draws = simulator.noise, draws

    def weights(self, x):
        log_w = -0.5 * (((self.features - x) / self.noise) ** 2).sum(axis=1)
        w = np.exp(log_w - log_w.max())
        return w / w.sum()

    def sample(self, x, n, rng):
        """(n posterior draws, effective sample size of the whole bank)."""
        w = self.weights(x)
        return self.theta[rng.choice(len(w), n, p=w)].astype(float), float(1 / (w ** 2).sum())


# --- the network: flow matching ------------------------------------------------

def _network(width=256, depth=4, frequencies=6):
    import torch
    from torch import nn

    class VectorField(nn.Module):
        """Velocity of a parameter vector on its way from noise (t = 0) to
        the posterior (t = 1), given the observation."""

        def __init__(self):
            super().__init__()
            self.register_buffer("frequencies", 2 * np.pi * torch.arange(1, frequencies + 1))
            layers, size = [], 5 + 4 + 2 * frequencies
            for _ in range(depth):
                layers += [nn.Linear(size, width), nn.SiLU()]
                size = width
            self.body = nn.Sequential(*layers, nn.Linear(width, 5))

        def forward(self, u, t, x):
            phase = t[:, None] * self.frequencies
            return self.body(torch.cat([u, x, torch.sin(phase), torch.cos(phase)], dim=1))

    return VectorField()


class Posterior:
    """A trained network with the scalings it was trained with."""

    def __init__(self, simulator, net, scale):
        self.simulator, self.net, self.scale = simulator, net, scale

    def sample(self, x, n, seed=0, steps=40):
        """n posterior draws for each observation: x is (4,) or (k, 4);
        returns (n, 5) or (k, n, 5). Midpoint integration of the flow."""
        import torch
        x = np.asarray(x, float)
        single = x.ndim == 1
        x = np.atleast_2d(x)
        s = self.scale
        condition = torch.tensor(np.repeat((x - s["x_mean"]) / s["x_std"], n, axis=0), dtype=torch.float32)
        u = torch.randn(len(condition), 5, generator=torch.Generator().manual_seed(seed))
        dt = 1.0 / steps
        with torch.no_grad():
            for k in range(steps):
                t = torch.full((len(u),), k * dt)
                half = u + 0.5 * dt * self.net(u, t, condition)
                u = u + dt * self.net(half, t + 0.5 * dt, condition)
        theta = self.simulator.from_unbounded(u.numpy().astype(float) * s["u_std"] + s["u_mean"])
        theta = theta.reshape(len(x), n, 5)
        return theta[0] if single else theta


def train(simulator, theta, x, epochs=None, batch=512, seed=0, steps=20_000):
    """Flow matching on (parameters, observation) pairs: the network learns
    the velocity that carries a noise sample straight to the parameters."""
    import torch
    torch.manual_seed(seed)
    u = simulator.to_unbounded(theta)
    scale = dict(u_mean=u.mean(axis=0), u_std=u.std(axis=0), x_mean=x.mean(axis=0), x_std=x.std(axis=0))
    u1 = torch.tensor((u - scale["u_mean"]) / scale["u_std"], dtype=torch.float32)
    cond = torch.tensor((x - scale["x_mean"]) / scale["x_std"], dtype=torch.float32)
    net, average = _network(), _network()
    average.load_state_dict(net.state_dict())
    if epochs is not None:
        steps = epochs * int(np.ceil(len(u1) / batch))
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=steps)
    net.train()
    for step in range(steps):
        rows = torch.randint(len(u1), (min(batch, len(u1)),))
        target, noise, t = u1[rows], torch.randn(len(rows), 5), torch.rand(len(rows))
        point = (1 - t[:, None]) * noise + t[:, None] * target
        loss = ((net(point, t, cond[rows]) - (target - noise)) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        with torch.no_grad():                    # the network sampled from is a running average of the weights
            decay = min(AVERAGING, (1 + step) / (10 + step))
            for kept, current in zip(average.parameters(), net.parameters()):
                kept.mul_(decay).add_(current, alpha=1 - decay)
    return Posterior(simulator, average.eval(), scale)


# --- comparisons -----------------------------------------------------------------

def with_change(theta):
    """Parameter draws as a dict, with the CSF thinning added."""
    out = {name: theta[..., k] for k, name in enumerate(PARAMETERS)}
    out["csf_change_mm"] = theta[..., 2] - theta[..., 3]
    return out


def describe(theta):
    return {name: dict(zip(("low", "median", "high"), np.quantile(v, [0.05, 0.5, 0.95]).tolist()))
            for name, v in with_change(theta).items()}


def classifier_two_sample(a, b, seed=0):
    """Accuracy of a classifier trained to tell two sets of parameter draws
    apart, by 5-fold cross-validation: 0.5 if they cannot be told apart."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.model_selection import cross_val_score
    features = lambda t: np.column_stack([t[:, :4], np.log(t[:, 4])])
    data = np.vstack([features(a), features(b)])
    labels = np.r_[np.zeros(len(a)), np.ones(len(b))]
    order = np.random.default_rng(seed).permutation(len(data))
    return float(cross_val_score(HistGradientBoostingClassifier(random_state=seed), data[order], labels[order],
                                 cv=5, scoring="accuracy").mean())


def interval_shift(estimate, reference):
    """Largest difference between two posteriors' 5%, 50% and 95% points
    over the parameters, in units of the reference's 90% interval width."""
    worst = 0.0
    for name, row in reference.items():
        width = row["high"] - row["low"]
        worst = max(worst, max(abs(estimate[name][k] - row[k]) for k in ("low", "median", "high")) / width)
    return worst


def coverage(truth, draws):
    """Fraction of patients whose true value lies inside the central interval
    of each level, per parameter. truth (k, 5), draws (k, n, 5)."""
    truth, draws = with_change(truth), with_change(draws)
    out = {}
    for name in truth:
        rank = (draws[name] < truth[name][:, None]).mean(axis=1)             # where the truth falls among the draws
        out[name] = [float((np.abs(rank - 0.5) <= level / 2).mean()) for level in LEVELS]
    return out


def recovery(truth, draws):
    """How well one patient's four numbers pin down each parameter: the
    correlation of the posterior median with the truth, and the width of the
    90% interval as a share of the prior's."""
    truth, draws = with_change(truth), with_change(draws)
    out = {}
    for name in truth:
        log = name == "fibers"
        value = (lambda v: np.log(v)) if log else (lambda v: v)
        low, mid, high = np.quantile(value(draws[name]), [0.05, 0.5, 0.95], axis=1)
        prior_low, prior_high = np.quantile(value(truth[name]), [0.05, 0.95])
        out[name] = dict(correlation=float(np.corrcoef(mid, value(truth[name]))[0, 1]),
                         interval_share_of_prior=float(np.median(high - low) / (prior_high - prior_low)))
    return out


def worst_coverage_error(table):
    return float(max(abs(c - level) for row in table.values() for c, level in zip(row, LEVELS)))


def _default_model():
    """The fiber model the calibrated simulator uses."""
    from control import calibrated
    return calibrated.MODEL


def run(model=None, seed=0):
    model = _default_model() if model is None else model
    simulator = Simulator(model)
    rng = np.random.default_rng(seed)
    grid = json.loads((RESULTS / f"calibration_{model}.json").read_text())
    grid_summary = {name: dict(low=grid["parameters"][name]["interval90"][0], median=grid["parameters"][name]["median"],
                               high=grid["parameters"][name]["interval90"][1]) for name in PARAMETERS}
    grid_summary["csf_change_mm"] = grid["parameters"]["csf_change_mm"]

    start = time.perf_counter()
    reference = Reference(simulator, REFERENCE_DRAWS)
    exact, ess = reference.sample(simulator.observed, POSTERIOR_SAMPLES, rng)
    print(f"reference: {REFERENCE_DRAWS:,} prior draws, effective sample size {ess:,.0f} "
          f"({time.perf_counter() - start:.0f} s)", flush=True)
    exact_summary = describe(exact)

    # synthetic patients for the coverage check: never trained on
    patients, observations = simulator.simulate(SYNTHETIC_PATIENTS, np.random.default_rng(seed + 100))
    theta_all, x_all = simulator.simulate(max(BUDGETS), np.random.default_rng(seed + 200))

    curve, posterior = [], None
    for budget in BUDGETS:
        start = time.perf_counter()
        posterior = train(simulator, theta_all[:budget], x_all[:budget], seed=seed)
        train_s = time.perf_counter() - start
        draws = posterior.sample(simulator.observed, POSTERIOR_SAMPLES, seed=seed)
        synthetic = posterior.sample(observations, 500, seed=seed + 1)
        row = dict(simulations=budget, train_seconds=train_s,
                   classifier_accuracy=classifier_two_sample(draws, exact),
                   interval_shift=interval_shift(describe(draws), exact_summary),
                   worst_coverage_error=worst_coverage_error(coverage(patients, synthetic)))
        curve.append(row)
        print(f"{budget:>7,} simulations: classifier accuracy {row['classifier_accuracy']:.3f}, largest shift of an "
              f"interval {100 * row['interval_shift']:.1f} % of its width, worst coverage error "
              f"{row['worst_coverage_error']:.3f}   ({train_s:.0f} s)", flush=True)

    # the full budget: everything else is reported for this network
    start = time.perf_counter()
    draws = posterior.sample(simulator.observed, POSTERIOR_SAMPLES, seed=seed)
    sample_s = time.perf_counter() - start
    synthetic = posterior.sample(observations, 500, seed=seed + 1)
    start = time.perf_counter()
    exact_synthetic = np.stack([reference.sample(x, 500, rng)[0] for x in observations[:200]])
    reference_s = (time.perf_counter() - start) / 200
    chronaxie = lambda theta: dict(zip(("low", "median", "high"),
                                       np.nanquantile(simulator.chronaxie_us(theta), [0.05, 0.5, 0.95]).tolist()))
    result = dict(
        fiber_model=model, simulations=max(BUDGETS), reference_draws=REFERENCE_DRAWS,
        reference_effective_sample_size=ess, synthetic_patients=SYNTHETIC_PATIENTS, levels=LEVELS.tolist(),
        posterior=dict(grid=grid_summary, importance_sampling=exact_summary, network=describe(draws)),
        chronaxie_us=dict(grid=grid["predictions"]["chronaxie_us"], importance_sampling=chronaxie(exact),
                          network=chronaxie(draws)),
        classifier_accuracy=curve[-1]["classifier_accuracy"],
        classifier_accuracy_of_two_reference_samples=classifier_two_sample(
            exact, reference.sample(simulator.observed, POSTERIOR_SAMPLES, np.random.default_rng(seed + 5))[0]),
        coverage=dict(network=coverage(patients, synthetic),
                      importance_sampling=coverage(patients[:200], exact_synthetic)),
        recovery_per_patient=recovery(patients, synthetic),
        seconds=dict(network_posterior=sample_s, network_training=curve[-1]["train_seconds"],
                     importance_sampling_posterior=reference_s),
        learning_curve=curve,
        marginals={name: dict(network=np.quantile(v, np.linspace(0.005, 0.995, 100)).tolist(),
                              importance_sampling=np.quantile(with_change(exact)[name], np.linspace(0.005, 0.995, 100)).tolist())
                   for name, v in with_change(draws).items()},
    )
    (RESULTS / f"inference_{model}.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def report(result):
    print(f"\n{'':24s}{'grid':>24s}{'importance sampling':>24s}{'network':>24s}")
    for name in (*PARAMETERS, "csf_change_mm"):
        scale = 1e-3 if name == "fibers" else 1
        cell = lambda row: f"{scale * row['median']:.3g} ({scale * row['low']:.3g} to {scale * row['high']:.3g})"
        print(f"{name:24s}" + "".join(f"{cell(result['posterior'][k][name]):>24s}"
                                      for k in ("grid", "importance_sampling", "network")))
    print(f"{'chronaxie_us':24s}" + "".join(
        f"{'{median:.0f} ({low:.0f} to {high:.0f})'.format(**result['chronaxie_us'][k]):>24s}"
        for k in ("grid", "importance_sampling", "network")))
    print(f"classifier accuracy, network against reference: {result['classifier_accuracy']:.3f} "
          f"(two reference samples: {result['classifier_accuracy_of_two_reference_samples']:.3f})")
    print(f"worst coverage error over parameters and levels: {worst_coverage_error(result['coverage']['network']):.3f}")
    print("one posterior: {network_posterior:.2f} s from the network, {importance_sampling_posterior:.2f} s by "
          "importance sampling; training {network_training:.0f} s".format(**result["seconds"]))
    print("recovered from one patient's four numbers (correlation of the posterior median with the truth, "
          "90% interval as a share of the prior's):")
    for name, row in result["recovery_per_patient"].items():
        print(f"  {name:22s}{row['correlation']:6.2f}{100 * row['interval_share_of_prior']:8.0f} %")


# --- figure ----------------------------------------------------------------------

BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"


def plot(model=None, out=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    model = _default_model() if model is None else model
    result = json.loads((RESULTS / f"inference_{model}.json").read_text())
    out = RESULTS / f"inference_{model}.png" if out is None else out
    shown = ("csf_seated_mm", "csf_lying_mm", "csf_change_mm", "fibers", "steepness_per_um", "pulse_width_ms")
    fig = plt.figure(figsize=(12.6, 6.4))
    grid = fig.add_gridspec(2, 5, width_ratios=[1, 1, 1, 0.3, 2.0], hspace=0.62, wspace=0.42,
                            left=0.055, right=0.985, top=0.84, bottom=0.12)

    def clean(ax):
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.tick_params(colors=MUTED, length=0)

    quantile_levels = np.linspace(0.005, 0.995, 100)
    for k, name in enumerate(shown):
        ax = fig.add_subplot(grid[k // 3, k % 3])
        scale = 1e-3 if name == "fibers" else 1
        row = result["marginals"][name]
        for key, color, width in (("importance_sampling", BLUE, 4.5), ("network", ORANGE, 1.8)):
            ax.plot(scale * np.array(row[key]), quantile_levels, color=color, lw=width,
                    alpha=0.55 if key == "importance_sampling" else 1, solid_capstyle="round")
        ax.set_xlabel(LABELS[name], color=MUTED, fontsize=9)
        ax.set_yticks([0, 0.5, 1])
        ax.set_yticklabels(["0", "0.5", "1"] if k % 3 == 0 else [])
        ax.grid(True, axis="y", color=GRID, lw=0.8)
        if name == "fibers":
            ax.set_xscale("log")
            ax.set_xticks([30, 100, 300])
            ax.set_xticklabels(["30", "100", "300"])
            ax.minorticks_off()
        clean(ax)
        if k == 0:
            ax.set_ylabel("Cumulative probability", color=MUTED, fontsize=9)
            ax.annotate("importance sampling\n(reference)", (0.04, 0.80), xycoords="axes fraction", color=BLUE, fontsize=8.5)
            ax.annotate("network", (0.04, 0.66), xycoords="axes fraction", color=ORANGE, fontsize=8.5)
        if k == 3:
            ax.set_ylabel("Cumulative probability", color=MUTED, fontsize=9)

    ax = fig.add_subplot(grid[:, 4])
    ax.plot([0, 1], [0, 1], color=MUTED, lw=1, ls=(0, (4, 3)))
    table = result["coverage"]["network"]
    for name, row in table.items():
        ax.plot(result["levels"], row, color=ORANGE, lw=1.2, alpha=0.7, marker="o", ms=4, mec="white", mew=0.8)
    n = result["synthetic_patients"]
    levels = np.linspace(0.02, 0.98, 50)
    band = 1.96 * np.sqrt(levels * (1 - levels) / n)
    ax.fill_between(levels, levels - band, levels + band, color=GRID, zorder=0)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.set_anchor("W")
    ax.set_xlabel("Interval the network claims", color=MUTED, fontsize=9)
    ax.set_ylabel("Share of synthetic patients whose\ntrue value is inside it", color=MUTED, fontsize=9)
    ax.set_title("Its intervals hold what they claim", loc="left", color=INK, fontsize=10.5, pad=20)
    ax.annotate(f"{n:,} synthetic patients, one line per quantity", (0, 1.025), xycoords="axes fraction",
                color=MUTED, fontsize=8.5)
    ax.grid(True, color=GRID, lw=0.8)
    clean(ax)
    ax.spines["bottom"].set_visible(False)

    fig.suptitle("A network trained on simulations alone reproduces the exact posterior", x=0.055, ha="left",
                 color=INK, fontsize=13)
    fig.text(0.055, 0.905, f"Posterior for the published patient medians, {result['simulations']:,} simulations",
             color=MUTED, fontsize=9.5)
    fig.savefig(out, dpi=160)
    print(f"wrote {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", default=_default_model(), choices=calibrate.MODELS)
    parser.add_argument("--plot", action="store_true", help="only draw the figure")
    args = parser.parse_args()
    if not args.plot:
        report(run(args.model))
    plot(args.model)


if __name__ == "__main__":
    main()
