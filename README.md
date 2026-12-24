# Closed-loop spinal cord stimulation: ECAP model, neural surrogate and controller

[![CI](https://github.com/SurajDhulipalla23/Closed-Loop-SCS-simulation/actions/workflows/ci.yml/badge.svg)](https://github.com/SurajDhulipalla23/Closed-Loop-SCS-simulation/actions/workflows/ci.yml)

Closed-loop spinal cord stimulators such as the Saluda Evoke record the evoked
compound action potential (ECAP) after each pulse and adjust the stimulus
current to hold it at a target. This repository contains:

- a **biophysical model** of that signal: a population of myelinated Aβ fibers
  in NEURON, stimulated by an extracellular field and recorded by a tripolar
  electrode;
- a **neural surrogate** that predicts fiber activation thresholds about 3,000
  times faster than the NEURON simulation it was trained on;
- a **closed-loop controller** that holds the ECAP at a target through posture
  changes, run against a fast simulator built from the other two.

| Component | Status |
|---|---|
| Fiber and ECAP model (`nerve_3D.py`) | Working, tested in CI |
| Neural surrogate (`surrogate/`) | Working, tested in CI |
| Finite-element field (COMSOL) | Included, but the exported field cannot activate the fibers; needs a re-run ([details](#known-limitations)) |
| Closed-loop controller (`control/`) | Working in simulation, tested in CI |
| MCP server (`scs_mcp/`) | Working, tested in CI |
| Comparison with human recordings (`validation/`) | Against published summary statistics from one study; agrees on threshold, not on recording-dependent quantities |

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

This is the variation a closed-loop stimulator corrects.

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

### Closing the loop

A controller adjusts the current after every pulse to hold the ECAP at its
target. Over a 60-second scenario in which the patient lies down, gets up,
coughs and walks:

| | Fixed current | Closed loop |
|---|---|---|
| Pulses within ±20% of the target ECAP | 62% | 99% |
| Pulses above 150% of the target | 28% | 0.1% |
| RMS ECAP error | 104% | 7.5% |

![Lead distance, stimulus current, ECAP and recruitment with and without feedback](control/results/closed_loop.png)

- The full model takes about six minutes per pulse, so the controller runs
  against a fast simulator built from the surrogate and stored single-fiber
  waveforms. It matches the full model's ECAP within 5% at five operating
  points.
- The controller changes the current by a percentage, not by a fixed amount.
  The ECAP grows about five times more steeply per mA when the cord is close,
  but almost equally per percentage change in current, so one gain suits every
  posture.
- Holding the ECAP constant does not hold recruitment constant: with the cord
  close the controller reaches the target with about 15% of fibers, against 59%
  at baseline. The model overstates the size of this effect (see below).

This is a simulation on a synthetic posture scenario. Details, the comparison
with a simpler controller and the limitations are in
[control/README.md](control/README.md).

### Against human recordings

The model's posture effect was compared with ECAP growth curves from spinal
cord stimulation patients, seated and supine, published by Brucker-Hahn et al.
(*J Neural Eng* 2023).

| Near posture relative to far | This model | Patients (12) |
|---|---|---|
| ECAP threshold | 64.7% lower | 65.7% lower (95% CI 59.1–73.0) |
| ECAP growth rate | 290% higher | 178.5% higher (95% CI 157.1–202.7) |

![Rise in growth rate against drop in threshold for this model, the published model and patients](validation/results/posture_comparison.png)

- The drop in threshold agrees. The rise in growth rate is overstated about
  1.4 times, because the homogeneous medium makes the recording too sensitive
  to distance.
- Absolute ECAPs are 4 to 10 times larger than the patients' medians.
- The fibers respond too quickly to pulse width: a chronaxie of 24 µs against a
  patient median of 258 µs.

This compares summary statistics from one paper, not raw recordings. Details
and what would fix each discrepancy are in
[validation/README.md](validation/README.md).

### Use it from an assistant

`scs_mcp/` wraps the simulator, the surrogate and the controllers as an
[MCP](https://modelcontextprotocol.io) server with six tools, so an assistant
such as Claude can run sweeps, find the current for a target ECAP or
recruitment, and test a controller by calling the model. For example, asked for
a 150 µV ECAP it proposes 4.5 mA at the baseline posture and reports that the
same current would give 262 µV if the cord moved 0.5 mm closer. Setup and the
tool list are in [scs_mcp/README.md](scs_mcp/README.md). It is a research
simulation, not a tool for programming a real stimulator.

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
pytest                                                 # 61 tests, under a minute
python nerve_3D.py --condition far --field analytic    # about 6 minutes
python nerve_3D.py --condition near --field analytic --save ecap_near.png
python -m surrogate.train --reuse                      # re-evaluate the saved surrogate
python -m control.simulate                             # closed-loop experiment, about 2 minutes
python -m validation.compare_posture                   # comparison with human recordings, seconds
python -m scs_mcp                                      # MCP server over stdio (see scs_mcp/README.md)
```

Add `--n-per-site 10` to `nerve_3D.py` for a run that takes seconds, and
`--help` for the other options. Commands for regenerating the surrogate's
dataset, retraining it and rebuilding the fast simulator are in
[surrogate/README.md](surrogate/README.md) and [control/README.md](control/README.md).

## Repository layout

| Path | Contents |
|---|---|
| `nerve_3D.py` | Fiber population, stimulation and ECAP recording |
| `sweeney.mod` | Node of Ranvier membrane mechanism for NEURON |
| `surrogate/` | Surrogate code, dataset, trained ensemble, results and write-up |
| `control/` | Fast ECAP simulator, controllers, posture scenario, results and write-up |
| `validation/` | Comparison with published human ECAP recordings, results and write-up |
| `scs_mcp/` | MCP server exposing the model as tools for an assistant |
| `tests/` | Physics checks for the model; tests for the surrogate, controller, comparison and MCP server |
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
  path. The cause is in the COMSOL geometry: the model is only 10 mm long and
  each electrode is a solid metal cylinder running its full length, so the
  current spreads evenly along it and the field does not vary along the cord.
  Fixing it needs a COMSOL re-run with a much longer axial domain, short
  contacts on an insulating lead body, and exports that span the whole fiber.
- **The controller is tested in simulation only,** on a synthetic posture
  scenario with idealized ECAP measurements. It is not the Evoke's algorithm.
- **Recording ignores tissue layers.** It uses a homogeneous medium rather than
  the finite-element model.
- **Simplified fibers.** Single-compartment nodes and ideal myelin, not a
  double-cable model such as MRG. The Sweeney parameters match the reference
  implementation in Duke's `dendra-models`, but the membrane responds too
  quickly to pulse width (chronaxie 24 µs against about 258 µs in patients).
- **ECAPs are too large and too sensitive to distance** compared with patient
  recordings, a consequence of the homogeneous medium.
- **One pulse shape.** Monophasic and rectangular; clinical pulses are
  biphasic or triphasic.

## Background

This started as a course project on the Evoke system. The modeling section of
the original report, including the description of the COMSOL geometry and
boundary conditions, is in [docs/original_report.md](docs/original_report.md).
Its ECAP values came from an earlier version of the code in which the fibers
had no ion channels, and are superseded by the results above.
