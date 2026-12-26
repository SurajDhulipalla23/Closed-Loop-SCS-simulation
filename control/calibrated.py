"""The fast ECAP simulator at the calibrated parameters.

    python -m control.calibrated          # writes control/data/plant_calibrated.npz

This is the simulator the closed-loop experiments and the MCP server use. It
is the simulator of the sensory MRG fiber with the patients' electrodes
(control/data/plant_population_mrg_sensory_clinical.npz) set up the way the
calibration to patient recordings says (validation/calibrate.py). Of the
three fiber models calibrated, that one fits the posture data best and comes
closest on the pulse-width data it was not fitted to:

- the patients' pulse: biphasic, at the calibrated pulse width;
- the fiber population from histology: fiber numbers falling steeply with
  diameter, and a fiber count inside the range two readings of the histology
  span;
- the dorsal CSF thickness seated and lying down, which is what the
  recordings pin down.

The stored file holds what that takes beyond that simulator: thresholds at
six pulse widths, the sub-fiber thresholds that resolve recruitment of the
first few percent of fibers, the best-fitting parameters and draws from their
posterior. load() gives the simulator at the most probable parameters, or at
any others.

Building it needs the surrogate thresholds the calibration caches
(validation/data/calibration_{tables,cells}_mrg_sensory.npy, not kept in git).
"""
import json
from pathlib import Path

import numpy as np

from control.plant import EcapPlant

HERE = Path(__file__).parent
DATA_PATH = HERE / "data" / "plant_calibrated.npz"
MODEL = "mrg_sensory"            # MODEL = "mrg" gives the simulator on the original MRG fiber
BASE_PATH = HERE / "data" / f"plant_population_{MODEL}_clinical.npz"
N_UNIT = 30_000                    # the fiber count the stored waveforms are scaled to
DISCOMFORT_UV = 19.4               # patients' median ECAP at discomfort (Brucker-Hahn et al. 2023)
DRAWS = 200
NAMES = ("pulse_width_ms", "steepness_per_um", "csf_seated_mm", "csf_lying_mm", "fibers")


def build(out=DATA_PATH, draws=DRAWS, seed=0):
    import fiber_models
    from validation import calibrate
    data = calibrate.HERE / "data"
    features = np.load(data / f"calibration_features_{MODEL}.npz")
    assert str(features["pulse"]) == "biphasic"
    base = EcapPlant(BASE_PATH)
    if fiber_models.get(MODEL).biphasic_surrogate() is None:      # cathodic surrogate, times the measured factor
        cached, factor = MODEL, calibrate.biphasic_factor(MODEL, base.diameters)
    else:                                                         # thresholds of the biphasic surrogate
        assert str(features["second_phase"]) == "surrogate"
        cached, factor = MODEL, np.ones((len(calibrate.PW_GRID), len(base.diameters)))
    tables = np.load(data / f"calibration_tables_{cached}.npy")                 # (pulse widths, fibers, postures)
    cells = np.load(data / f"calibration_cells_{cached}.npy", mmap_mode="r")    # (..., sub-fibers)
    reference = int(np.argmin(np.abs(calibrate.PW_GRID - base.pulse_width)))

    target = calibrate.targets(json.loads(calibrate.REFERENCE.read_text()))
    prior = calibrate.anatomical_prior()
    recorded, log_like, weight, _ = calibrate.posterior(features["features"].astype(float), target, prior)
    grids = (calibrate.PW_GRID[recorded], calibrate.STEEPNESS, calibrate.DCSF_GRID, calibrate.DCSF_GRID,
             calibrate.N_GRID)
    weight = weight * np.exp(log_like - log_like.max())
    best = np.unravel_index(int(np.argmax(weight)), weight.shape)          # the most probable grid point
    flat = np.random.default_rng(seed).choice(weight.size, draws, p=weight.ravel() / weight.sum())
    drawn = np.unravel_index(flat, weight.shape)

    np.savez_compressed(
        out,
        pulse_widths_ms=calibrate.PW_GRID,
        thresholds_by_pw_ma=(tables * factor[:, :, None]).astype(np.float32),
        cells=(np.array(cells[reference]) * factor[reference][:, None, None]).astype(np.float32),
        reference_pulse_width=reference,
        best=np.array([grid[i] for grid, i in zip(grids, best)]),
        draws=np.stack([grid[i] for grid, i in zip(grids, drawn)], axis=1),
        names=np.array(NAMES),
    )
    print(f"wrote {out} ({Path(out).stat().st_size / 1e6:.1f} MB)")
    print("most probable:", dict(zip(NAMES, np.round([grid[i] for grid, i in zip(grids, best)], 3))))


def parameters(path=DATA_PATH):
    """The best-fitting parameters and the posterior draws, as dictionaries."""
    data = np.load(path)
    return dict(zip(NAMES, map(float, data["best"]))), [dict(zip(NAMES, map(float, row))) for row in data["draws"]]


def _base(path=DATA_PATH):
    data = np.load(path)
    plant = EcapPlant(BASE_PATH)
    reference = int(data["reference_pulse_width"])
    plant.pulse_widths = data["pulse_widths_ms"]
    plant._thresholds_by_pw = data["thresholds_by_pw_ma"].astype(float)
    plant.thresholds_ma = plant._thresholds_by_pw[reference]
    plant.cells = data["cells"]
    plant.pulse_width = float(plant.pulse_widths[reference])
    return plant


def configure(plant, pulse_width_ms, steepness_per_um, csf_seated_mm, csf_lying_mm, fibers):
    """The simulator at these parameters. Its baseline posture is the seated
    CSF thickness; `lying` is the thickness lying down."""
    weights = np.exp(-steepness_per_um * (plant.diameters - plant.diameters.min()))
    out = plant.at_pulse_width(pulse_width_ms).with_weights(weights).with_fibers(fibers / N_UNIT)
    out.baseline, out.lying, out.fibers = float(csf_seated_mm), float(csf_lying_mm), float(fibers)
    out.steepness = float(steepness_per_um)
    return out


def load(values=None, path=DATA_PATH):
    """The calibrated simulator: at the best fit, or at `values` (a dictionary
    with the keys of NAMES, for instance one posterior draw)."""
    return configure(_base(path), **(parameters(path)[0] if values is None else values))


def ensemble(path=DATA_PATH):
    """One simulator per posterior draw (they share the stored arrays)."""
    base = _base(path)
    return [configure(base, **values) for values in parameters(path)[1]]


def operating_point(plant, fraction=0.5):
    """(programmed current [mA], target ECAP [uV]) at the baseline posture:
    the current whose ECAP is this fraction of the patients' median ECAP at
    discomfort."""
    target = fraction * DISCOMFORT_UV
    return plant.current_for(target, plant.baseline), target


if __name__ == "__main__":
    build()
