# Closed-loop spinal cord stimulation: ECAP model and neural surrogate

[![CI](https://github.com/SurajDhulipalla23/Closed-Loop-SCS-simulation/actions/workflows/ci.yml/badge.svg)](https://github.com/SurajDhulipalla23/Closed-Loop-SCS-simulation/actions/workflows/ci.yml)

Closed-loop spinal cord stimulators such as the Saluda Evoke record the evoked
compound action potential (ECAP) after each pulse and adjust the stimulus
current to hold it at a target. This repository contains:

- a **biophysical model** of that signal: a population of myelinated Aβ fibers
  in NEURON, stimulated by an extracellular field and recorded by a tripolar
  electrode;
- a **neural surrogate** that predicts fiber activation thresholds about 3,000
  times faster than the NEURON simulation it was trained on.

| Component | Status |
|---|---|
| Fiber and ECAP model (`nerve_3D.py`) | Working, tested in CI |
| Neural surrogate (`surrogate/`) | Working, tested in CI |
| Finite-element field (COMSOL) | Included, but the exported field cannot activate the fibers; needs a re-run ([details](#known-limitations)) |
| Closed-loop controller | Not implemented yet |

## Results

### The same pulse is not the same dose

The spinal cord moves relative to the lead with posture. Moving the fibers
1.5 mm closer to the electrode takes a fixed 6 mA, 0.1 ms cathodic pulse from
recruiting 71% of the fibers to recruiting all of them.

| Posture | Electrode-to-fiber distance | Fibers recruited at 6 mA | ECAP amplitude (N1–P2) |
|---|---|---|---|
| Far | 4.5–5.5 mm | 214 / 300 (71%) | 230 µV |
| Near | 3.0–4.0 mm | 300 / 300 (100%) | 606 µV |

![Recruitment curves of the two postures, from NEURON and from the surrogate](surrogate/results/recruitment.png)

This is the variation a closed-loop stimulator corrects. The model shows the
size of the problem; it does not yet contain the controller that solves it.

These numbers use an analytic field (a point source in a homogeneous medium),
not the finite-element model. The absolute ECAP amplitudes have not been
validated against recordings, and the near-posture ECAP is larger both because
more fibers fire and because the recording contacts are closer to them.

### Neural surrogate

A five-model CNN ensemble takes the extracellular potential along a fiber and
the pulse width, and predicts the amplitude at which the fiber fires. Median
error against NEURON on four held-out test sets:

| Test set | CNN ensemble | Boosted trees on hand features | Activating-function rule |
|---|---|---|---|
| Held out, same distribution | **0.09%** | 0.50% | 21.3% |
| Unseen electrode configuration (tripolar) | **0.24%** | 0.77% | 22.2% |
| Unseen electrode distance (12–16 mm) | **4.5%** | 7.4% | 27.0% |
| Unseen fiber diameter (12–16 µm) | **0.13%** | 0.64% | 24.0% |

- It reproduces both recruitment curves above to within 1 percentage point.
- Its uncertainty estimate is 77 times larger on the unseen-distance set, where
  its error is also largest.
- Fiber diameter never enters the model: in this fiber model the potentials at
  the nodes fully determine the threshold, which a test verifies in NEURON.

Method, figures, baselines and limitations are in
[surrogate/README.md](surrogate/README.md).

## How the model works

1. **Field.** The extracellular potential along each fiber for 1 mA of
   stimulus, from an analytic point source (`--field analytic`) or from a
   COMSOL line export (`--field comsol`).
2. **Fibers.** 100 fibers at each of three electrode distances. Diameters are
   drawn from N(9, 1) µm limited to 6–12 µm. Each fiber is a chain of nodes of
   Ranvier with the Sweeney et al. (1987) mammalian sodium and leak currents
   (`sweeney.mod`), joined by perfectly insulated internodes 100 fiber
   diameters long.
3. **Stimulus.** The field is applied as a rectangular pulse and scaled by the
   stimulus current.
4. **Recording.** Each node's membrane current is treated as a point source in
   a homogeneous medium. A tripolar electrode 35 mm from the stimulus records
   the centre contact minus the mean of two reference contacts 4 mm either
   side. The sum over fibers, scaled to 30,000 dorsal column fibers, is the
   ECAP; its amplitude is measured from the N1 trough to the P2 peak.

## Quick start

```bash
pip install -r requirements.txt
nrnivmodl                                              # compile sweeney.mod
pytest                                                 # 20 tests, under a minute
python nerve_3D.py --condition far --field analytic    # about 6 minutes
python nerve_3D.py --condition near --field analytic --save ecap_near.png
python -m surrogate.train --reuse                      # re-evaluate the saved surrogate
```

Add `--n-per-site 10` to `nerve_3D.py` for a run that takes seconds, and
`--help` for the other options. Commands for regenerating the surrogate's
dataset and retraining it are in [surrogate/README.md](surrogate/README.md).

## Repository layout

| Path | Contents |
|---|---|
| `nerve_3D.py` | Fiber population, stimulation and ECAP recording |
| `sweeney.mod` | Node of Ranvier membrane mechanism for NEURON |
| `surrogate/` | Surrogate code, dataset, trained ensemble, results and write-up |
| `tests/` | Physics checks for the model and regression tests for the surrogate |
| `515Project.mph` | COMSOL model of the lower thoracic spinal cord and lead |
| `Fiber*.csv`, `fiber*.csv` | COMSOL potential along three fiber paths, far and near postures |
| `Electric*.csv` | Other COMSOL field exports; not used by the current code |
| `docs/original_report.md` | Modeling section of the original course report (superseded) |
| `2D_nerveModel.py`, `CNAP.py`, `ECAP.py`, `AB_fiber_stim.py`, `Laplace.py`, `HW1.py` | Earlier exploratory scripts; not maintained or tested |

## Known limitations

- **The COMSOL field cannot activate the fibers.** With `--field comsol` no
  fiber fires at 6 mA in either posture; even the most excitable fiber would
  need about 1,000 mA. The
  exported potential varies by only about 0.03 mV per mA along each 10 mm
  path. The likely cause is that the model is only 10 mm long with insulating
  end faces, which makes the field nearly uniform along the cord. Fixing it
  needs a COMSOL re-run with a much longer axial domain and exports that span
  the whole fiber.
- **No controller.** Nothing here adjusts the stimulus from the measured ECAP.
- **Recording ignores tissue layers.** It uses a homogeneous medium rather than
  the finite-element model.
- **Simplified fibers.** Single-compartment nodes and ideal myelin, not a
  double-cable model such as MRG. The Sweeney rate constants were written from
  the published model and have not been checked against a reference
  implementation.
- **One pulse shape.** Monophasic and rectangular; clinical pulses are
  biphasic or triphasic.

## Background

This started as a course project on the Evoke system. The modeling section of
the original report, including the description of the COMSOL geometry and
boundary conditions, is in [docs/original_report.md](docs/original_report.md).
Its ECAP values came from an earlier version of the code in which the fibers
had no ion channels, and are superseded by the results above.
