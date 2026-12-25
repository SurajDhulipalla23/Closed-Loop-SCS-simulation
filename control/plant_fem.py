"""The fast ECAP simulator, built from the finite-element fields.

    python -m control.plant_fem                # builds control/data/plant_fem.npz, ~15 min
    python -m control.plant_fem --reference    # full-model runs to check it against, ~10 min

Same three ingredients as control/plant.py (surrogate thresholds, stored
single-fiber waveforms, firing delays), with two differences:

- the posture coordinate is the dorsal CSF thickness, not the distance from a
  point source, and each fiber keeps its place in the dorsal columns;
- stimulation and recording both go through the layered volume conductor.

The result loads with control.plant.EcapPlant.
"""
import argparse
import multiprocessing as mp
from pathlib import Path

import numpy as np

from control.plant import DRIVE_GRID, TEMPLATE_DRIVE, TEMPLATE_DT, TEMPLATE_END_MS

DATA_PATH = Path(__file__).parent / "data" / "plant_fem.npz"
REFERENCE_PATH = Path(__file__).parent / "data" / "full_model_reference_fem.json"
REFERENCE_POSTURES = {"near": 2.0, "reference": 3.2, "far": 4.4}
REFERENCE_DRIVES = (1.2, 2.0)              # multiples of the current that recruits 10% of fibers
BASELINE_DCSF = 3.2                        # [mm] reference posture of Brucker-Hahn et al. 2023
TEMPLATE_DCSF = 3.25                       # posture in which the waveforms are recorded
DELAY_GRID = np.array([1.5, 2.75, 4.0, 5.25])
PW_MS = 0.1


def surrogate_thresholds(field, d_um, offset, site, contacts=None):
    """Thresholds [mA] of each fiber at each solved posture."""
    from fem import population, surrogate
    from surrogate import fields as windows, train
    ensemble = train.load_ensemble(surrogate.MODEL_PATH)
    columns = []
    for dcsf in field.dcsf:
        shape, scale = windows.normalize(windows.drive(population.stimulus(field, d_um, offset, site, dcsf, contacts)))
        log_thr, _ = ensemble.predict(dict(shape=shape, scale=scale,
                                           log_pw=np.full(len(d_um), np.log10(PW_MS))))
        columns.append(10 ** log_thr)
    return np.stack(columns, axis=1)


def _delay_task(task):
    """Firing delay of one fiber on the (drive, posture) grid, relative to the
    condition its waveform was recorded in. Runs in a worker process."""
    from surrogate import simulate
    d_um, offset, phi, thresholds, reference_phi, reference_ma = task
    fiber = simulate.ThresholdFiber(d_um, offset)
    reference = fiber.arrival_time(reference_ma * reference_phi, PW_MS)
    table = np.array([[fiber.arrival_time(drive * thr * field, PW_MS) for field, thr in zip(phi, thresholds)]
                      for drive in DRIVE_GRID]) - reference
    for row in range(len(DRIVE_GRID) - 2, -1, -1):       # no spike just above threshold:
        missing = np.isnan(table[row])                   # use the next stronger drive
        table[row, missing] = table[row + 1, missing]
    return table


def firing_delays(field, d_um, offset, site, thresholds, workers, contacts=None):
    """Delay table (fibers, drive grid, delay postures) [ms]."""
    from fem import population
    from surrogate import simulate
    phi = np.stack([population.stimulus(field, d_um, offset, site, dcsf, contacts) for dcsf in DELAY_GRID], axis=1)
    reference_phi = population.stimulus(field, d_um, offset, site, TEMPLATE_DCSF, contacts)
    at = lambda dcsf: int(np.argmin(np.abs(field.dcsf - dcsf)))
    tasks = [(d_um[i], offset[i], phi[i], thresholds[i, [at(d) for d in DELAY_GRID]],
              reference_phi[i], TEMPLATE_DRIVE * thresholds[i, at(TEMPLATE_DCSF)]) for i in range(len(d_um))]
    with mp.get_context("spawn").Pool(workers, initializer=simulate._init_worker) as pool:
        return np.stack(pool.map(_delay_task, tasks, chunksize=4))


def site_waveforms(field, site, d_um, drive_ma, contacts=None, recording=None):
    """Contribution of each fiber of one site to the recording [mV] in every
    solved posture, after one suprathreshold pulse. Returns (t, waveforms)."""
    import nerve_3D as model
    from neuron import h

    fibers = [model.Fiber(i, d) for i, d in enumerate(d_um)]
    stim = [-amp * model.fem_potential(site, TEMPLATE_DCSF, f.z, contacts) for f, amp in zip(fibers, drive_ma)]
    t_vec = h.Vector().record(h._ref_t, model.REC_DT)
    h.dt = model.DT
    h.finitialize(model.V_REST)
    h.continuerun(model.STIM_DELAY)
    for fiber, potential in zip(fibers, stim):
        fiber.set_field(potential)
    h.continuerun(model.STIM_DELAY + model.STIM_DUR)
    for fiber, potential in zip(fibers, stim):
        fiber.set_field(np.zeros_like(potential))
    h.continuerun(model.TSTOP)
    if not all(f.fired() for f in fibers):
        raise RuntimeError("a fiber did not fire at 1.5x its surrogate threshold")

    t = np.array(t_vec)
    keep = np.flatnonzero((t > model.STIM_DELAY + model.STIM_DUR + 0.3) & (t <= TEMPLATE_END_MS))
    keep = keep[::int(round(TEMPLATE_DT / model.REC_DT))]
    waves = np.empty((len(fibers), len(field.dcsf), len(keep)))
    for i, fiber in enumerate(fibers):
        currents = fiber.node_currents()[:, keep]
        for j, dcsf in enumerate(field.dcsf):
            waves[i, j] = model.fem_recording(site, dcsf, recording)(fiber.z, currents)
    return t[keep], waves


def build(out=DATA_PATH, workers=8, contacts=None, recording=None):
    """`contacts` and `recording` give the stimulating and recording
    configurations as (offset along the lead [mm], weight) pairs; the defaults
    are one cathode with a distant return and a tripolar recording."""
    import nerve_3D as model
    from fem import fields, population

    model.load_mechanisms()
    field = fields.load()
    d_um, offset, site = population.fibers(field.n_sites)
    thresholds = surrogate_thresholds(field, d_um, offset, site, contacts)
    print(f"thresholds at {BASELINE_DCSF} mm: {np.quantile(thresholds[:, np.argmin(np.abs(field.dcsf - 3.25))], [0, 0.1, 0.5, 1]).round(1)} mA "
          "(lowest, 10%, median, highest)", flush=True)

    delays = firing_delays(field, d_um, offset, site, thresholds, workers, contacts)
    print(f"firing delays measured: {delays.min():+.3f} to {delays.max():+.3f} ms", flush=True)

    reference = int(np.argmin(np.abs(field.dcsf - TEMPLATE_DCSF)))
    templates = np.empty((len(d_um), len(field.dcsf), 0))
    for s in range(field.n_sites):
        rows = np.flatnonzero(site == s)
        t, waves = site_waveforms(field, s, d_um[rows], TEMPLATE_DRIVE * thresholds[rows, reference], contacts, recording)
        if templates.shape[2] == 0:
            templates = np.empty((len(d_um), len(field.dcsf), len(t)))
        templates[rows] = waves
        print(f"waveforms recorded for site {s + 1}/{field.n_sites}", flush=True)
    # scale the simulated sample to the full population, mV -> uV
    templates *= (model.N_FIBERS_REAL / len(d_um)) * 1e3
    scale = np.abs(templates).max() / 1e4                  # keeps float16 well within range

    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, t_ms=t, thresholds_ma=thresholds.astype(np.float32),
                        templates=(templates / scale).astype(np.float16), template_scale_uv=scale,
                        delay_ms=delays.astype(np.float32), site_offset_mm=np.zeros(len(d_um)), d_um=d_um,
                        site=site, threshold_grid=field.dcsf, template_grid=field.dcsf, delay_grid=DELAY_GRID,
                        posture_range=np.array([field.dcsf[0], field.dcsf[-1]]), baseline=BASELINE_DCSF,
                        max_current=float(2 * thresholds.max()))
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")


# --- full-model runs to check the plant against ------------------------------

def _reference_task(task):
    """One site of one full nerve_3D pulse. Runs in a worker process."""
    import nerve_3D as model
    site, d_um, dcsf, current_ma, contacts, recording = task
    t, ecap, fired = model.simulate_site(d_um, lambda z: model.fem_potential(site, dcsf, z, contacts),
                                         model.fem_recording(site, dcsf, recording), -current_ma)
    return t, ecap, int(fired)


def full_model_reference(out=REFERENCE_PATH, workers=8, plant_path=DATA_PATH, contacts=None, recording=None):
    """Run the full model (every fiber in NEURON, no surrogate, no stored
    waveforms) at a few operating points chosen from the plant's thresholds."""
    import json

    import nerve_3D as model
    from control.plant import EcapPlant
    from fem import fields, population
    from surrogate import simulate

    field, plant = fields.load(), EcapPlant(plant_path)
    d_um, _, site = population.fibers(field.n_sites)
    rows = []
    with mp.get_context("spawn").Pool(workers, initializer=simulate._init_worker) as pool:
        for posture, dcsf in REFERENCE_POSTURES.items():
            perception = float(np.quantile(plant.thresholds(dcsf), 0.10, method="higher"))
            for drive in REFERENCE_DRIVES:
                current = round(drive * perception, 1)
                parts = pool.map(_reference_task, [(s, d_um[site == s], dcsf, current, contacts, recording)
                                                         for s in range(field.n_sites)])
                t = parts[0][0]
                ecap_uv = sum(part[1] for part in parts) * (model.N_FIBERS_REAL / len(d_um)) * 1e3
                rows.append(dict(posture=posture, distance_mm=dcsf, current_ma=current,
                                 fired=sum(part[2] for part in parts), n_fibers=len(d_um),
                                 ecap_uv=float(model.ecap_amplitude(t, ecap_uv))))
                print(rows[-1], flush=True)
    out.write_text(json.dumps(rows, indent=2) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build the fast ECAP plant from the finite-element fields.")
    parser.add_argument("--reference", action="store_true",
                        help="run the full model at a few operating points instead of building")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out", type=Path, default=DATA_PATH)
    args = parser.parse_args()
    if args.reference:
        full_model_reference(workers=args.workers)
    else:
        build(args.out, args.workers)
