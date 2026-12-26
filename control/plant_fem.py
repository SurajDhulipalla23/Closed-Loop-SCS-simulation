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


def surrogate_thresholds(field, d_um, offset, site, contacts=None, model="sweeney", pw_ms=PW_MS, biphasic=False,
                         general=False):
    """Thresholds [mA] of each fiber at each solved posture, for the pulse
    the model's surrogate was trained on; with `biphasic`, for the biphasic
    pulse (the model must have a surrogate for it: fiber_models.py), from
    the network trained also on the calibration's fibers unless `general`."""
    import fiber_models
    from fem import population
    from surrogate import fields as windows, train
    path, flag = (fiber_models.get(model).biphasic_surrogate(general) if biphasic
                  else (fiber_models.get(model).surrogate_path, 0.0))
    ensemble = train.load_ensemble(path)
    columns = []
    for dcsf in field.dcsf:
        shape, scale = windows.normalize(windows.drive(
            population.stimulus(field, d_um, offset, site, dcsf, contacts, model)))
        log_thr, _ = ensemble.predict(dict(shape=shape, scale=scale, d_um=np.asarray(d_um, float),
                                           log_pw=np.full(len(d_um), np.log10(pw_ms)),
                                           biphasic=np.full(len(d_um), flag)))
        columns.append(10 ** log_thr)
    return np.stack(columns, axis=1)


def _delay_task(task):
    """Firing delay of one fiber on the (drive, posture) grid, relative to the
    condition its waveform was recorded in. Runs in a worker process."""
    import gc
    import fiber_models
    from surrogate import simulate
    d_um, offset, phi, thresholds, reference_phi, reference_ma, model = task
    gc.collect()                     # no fiber of an earlier task may be left in NEURON
    fiber = simulate.ThresholdFiber(d_um, offset, model)
    reference = fiber.arrival_time(reference_ma * reference_phi, PW_MS)      # as the waveform was recorded: one phase
    if fiber_models.get(model).pulse == "biphasic":                          # the thresholds are for the biphasic pulse
        fiber.gap_ms = simulate.GAP_MS
    table = np.array([[fiber.arrival_time(drive * thr * field, PW_MS) for field, thr in zip(phi, thresholds)]
                      for drive in DRIVE_GRID]) - reference
    return fill_missing(table)


def fill_missing(table):
    """Fill the entries of a (drive, posture) delay table where no spike
    arrived. Just above threshold that can happen within the simulated time:
    use the next stronger drive. Far above the threshold of a fiber that needs
    tens of mA the stimulus is hundreds of mA, the fiber is blocked on the way
    to the probe and there is no arrival time at all: use the next weaker
    drive (no current the simulator is used at reaches those entries)."""
    table = table.copy()
    for row in range(len(DRIVE_GRID) - 2, -1, -1):
        missing = np.isnan(table[row])
        table[row, missing] = table[row + 1, missing]
    for row in range(1, len(DRIVE_GRID)):
        missing = np.isnan(table[row])
        table[row, missing] = table[row - 1, missing]
    return table


def firing_delays(field, d_um, offset, site, thresholds, workers, contacts=None, model="sweeney"):
    """Delay table (fibers, drive grid, delay postures) [ms]."""
    from fem import population
    from surrogate import simulate
    phi = np.stack([population.stimulus(field, d_um, offset, site, dcsf, contacts, model) for dcsf in DELAY_GRID],
                   axis=1)
    reference_phi = population.stimulus(field, d_um, offset, site, TEMPLATE_DCSF, contacts, model)
    at = lambda dcsf: int(np.argmin(np.abs(field.dcsf - dcsf)))
    tasks = [(d_um[i], offset[i], phi[i], thresholds[i, [at(d) for d in DELAY_GRID]],
              reference_phi[i], TEMPLATE_DRIVE * thresholds[i, at(TEMPLATE_DCSF)], model) for i in range(len(d_um))]
    with mp.get_context("spawn").Pool(workers, initializer=simulate._init_worker) as pool:
        return np.stack(pool.map(_delay_task, tasks, chunksize=4))


def _options(contacts):
    return {} if contacts is None else dict(contacts=contacts)


def _site_task(task):
    """site_waveforms for one site, a few fibers at a time. Runs in a worker."""
    from fem import fields
    field_path, site, d_um, drive_ma, contacts, recording, postures, fiber_model = task
    field = fields.load(*([] if field_path is None else [field_path]))
    parts = [site_waveforms(field, site, d_um[rows], drive_ma[rows], contacts, recording, postures, fiber_model)
             for rows in np.array_split(np.arange(len(d_um)), max(1, len(d_um) // 10))]
    return parts[0][0], np.concatenate([waves for _, waves in parts])


def site_waveforms(field, site, d_um, drive_ma, contacts=None, recording=None, postures=None,
                   fiber_model="sweeney"):
    """Contribution of each fiber of one site to the recording [mV] in every
    posture of `postures` (default: every solved one), after one
    suprathreshold pulse. Returns (t, waveforms)."""
    import fiber_models
    import nerve_3D as model
    from neuron import h

    import gc
    gc.collect()                     # no fiber of an earlier call may be left in NEURON
    fiber_model = fiber_models.get(fiber_model)
    fibers = [fiber_model.fiber(i, d) for i, d in enumerate(d_um)]
    postures = field.dcsf if postures is None else postures
    stim = [-amp * field.potential(f.z - model.Z_STIM, site, TEMPLATE_DCSF, **_options(contacts))
            for f, amp in zip(fibers, drive_ma)]
    t_vec = h.Vector().record(h._ref_t, model.REC_DT)
    h.dt = fiber_model.dt
    fiber_model.initialize()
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
    waves = np.empty((len(fibers), len(postures), len(keep)))
    for i, fiber in enumerate(fibers):
        currents = fiber.node_currents()[:, keep]
        for j, dcsf in enumerate(postures):
            sensitivity = field.recording(fiber.z - model.Z_REC, site, dcsf, **_options(recording))
            waves[i, j] = (currents * sensitivity[:, None]).sum(axis=0)
    return t[keep], waves


def build(out=DATA_PATH, workers=8, contacts=None, recording=None, field_path=None, fibers=None,
          template_postures=None, fiber_model="sweeney"):
    """`contacts` and `recording` give the stimulating and recording
    configurations as (offset along the lead [mm], weight) pairs; the defaults
    are one cathode with a distant return and a tripolar recording.

    `field_path` selects the solved fields and `fibers` the population, as
    (diameter [um], node offset, site); the defaults are the block of sites in
    the dorsal columns and population.fibers(). `template_postures` lists the
    postures the waveforms are stored at (evenly spaced; default every solved
    posture), which also sets the range of postures the plant covers.
    `fiber_model` is "sweeney" or "mrg" (fiber_models.py)."""
    import fiber_models
    import nerve_3D as model
    from fem import fields, population
    from surrogate import simulate

    model.load_mechanisms()
    field = fields.load(*([] if field_path is None else [field_path]))
    d_um, offset, site = population.fibers(field.n_sites) if fibers is None else fibers
    postures = field.dcsf if template_postures is None else np.asarray(template_postures, float)
    thresholds = surrogate_thresholds(field, d_um, offset, site, contacts, fiber_model,
                                      biphasic=fiber_models.get(fiber_model).pulse == "biphasic")
    print(f"thresholds at {BASELINE_DCSF} mm: {np.quantile(thresholds[:, np.argmin(np.abs(field.dcsf - 3.25))], [0, 0.1, 0.5, 1]).round(1)} mA "
          "(lowest, 10%, median, highest)", flush=True)

    delays = firing_delays(field, d_um, offset, site, thresholds, workers, contacts, fiber_model)
    print(f"firing delays measured: {delays.min():+.3f} to {delays.max():+.3f} ms", flush=True)

    reference = int(np.argmin(np.abs(field.dcsf - TEMPLATE_DCSF)))
    tasks = [(field_path, s, d_um[site == s], TEMPLATE_DRIVE * thresholds[site == s, reference], contacts,
              recording, postures, fiber_model) for s in range(field.n_sites)]
    with mp.get_context("spawn").Pool(min(workers, 6), initializer=simulate._init_worker) as pool:
        parts = pool.map(_site_task, tasks, chunksize=1)
    t = parts[0][0]
    templates = np.empty((len(d_um), len(postures), len(t)))
    for s, (_, waves) in enumerate(parts):
        templates[site == s] = waves
    print(f"waveforms recorded for {field.n_sites} sites", flush=True)
    # scale the simulated sample to the full population, mV -> uV
    templates *= (model.N_FIBERS_REAL / len(d_um)) * 1e3
    scale = np.abs(templates).max() / 1e4                  # keeps float16 well within range

    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, t_ms=t, thresholds_ma=thresholds.astype(np.float32),
                        templates=(templates / scale).astype(np.float16), template_scale_uv=scale,
                        delay_ms=delays.astype(np.float32), site_offset_mm=np.zeros(len(d_um)), d_um=d_um,
                        site=site, threshold_grid=field.dcsf, template_grid=postures, delay_grid=DELAY_GRID,
                        posture_range=np.array([postures[0], postures[-1]]), baseline=BASELINE_DCSF,
                        max_current=float(2 * thresholds.max()))
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")


def refresh_thresholds(path, contacts=None, field_path=None, fibers=None, fiber_model="sweeney"):
    """Replace a built plant's thresholds with the current surrogate's, after
    the surrogate was retrained. Waveforms and firing delays are kept."""
    import fiber_models
    from fem import fields, population
    field = fields.load(*([] if field_path is None else [field_path]))
    d_um, offset, site = population.fibers(field.n_sites) if fibers is None else fibers
    saved = dict(np.load(path))
    thresholds = surrogate_thresholds(field, d_um, offset, site, contacts, fiber_model,
                                      biphasic=fiber_models.get(fiber_model).pulse == "biphasic")
    change = 100 * np.abs(thresholds / saved["thresholds_ma"] - 1)
    saved.update(thresholds_ma=thresholds.astype(np.float32), max_current=float(2 * thresholds.max()))
    np.savez_compressed(path, **saved)
    print(f"thresholds replaced in {path}: median change {np.median(change):.2f} %, largest {change.max():.1f} %")


# --- full-model runs to check the plant against ------------------------------

def _reference_task(task):
    """One site of one full nerve_3D pulse. Runs in a worker process."""
    import nerve_3D as model
    from fem import fields
    site, d_um, dcsf, current_ma, contacts, recording, field_path, fiber_model = task
    field = fields.load(*([] if field_path is None else [field_path]))

    def record(z_mm, currents_ma):
        sensitivity = field.recording(z_mm - model.Z_REC, site, dcsf, **_options(recording))
        return (currents_ma * sensitivity[:, None]).sum(axis=0)

    t, ecap, fired = model.simulate_site(
        d_um, lambda z: field.potential(z - model.Z_STIM, site, dcsf, **_options(contacts)), record, -current_ma,
        fiber_model)
    return t, ecap, int(fired)


def full_model_reference(out=REFERENCE_PATH, workers=8, plant_path=DATA_PATH, contacts=None, recording=None,
                         field_path=None, fibers=None, postures=None, drives=REFERENCE_DRIVES,
                         fiber_model="sweeney"):
    """Run the full model (every fiber in NEURON, no surrogate, no stored
    waveforms) at a few operating points chosen from the plant's thresholds."""
    import json

    import nerve_3D as model
    from control.plant import EcapPlant
    from fem import fields, population
    from surrogate import simulate

    field, plant = fields.load(*([] if field_path is None else [field_path])), EcapPlant(plant_path)
    d_um, _, site = population.fibers(field.n_sites) if fibers is None else fibers
    rows = []
    with mp.get_context("spawn").Pool(workers, initializer=simulate._init_worker) as pool:
        for posture, dcsf in (REFERENCE_POSTURES if postures is None else postures).items():
            perception = float(np.quantile(plant.thresholds(dcsf), 0.10, method="higher"))
            for drive in drives:
                current = round(drive * perception, 1)
                parts = pool.map(_reference_task, [(s, d_um[site == s], dcsf, current, contacts, recording, field_path,
                                                          fiber_model)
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
