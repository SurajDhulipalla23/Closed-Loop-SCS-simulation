# Closed-loop spinal cord stimulation: ECAP model, neural surrogate and controller

[![CI](https://github.com/SurajDhulipalla23/Closed-Loop-SCS-simulation/actions/workflows/ci.yml/badge.svg)](https://github.com/SurajDhulipalla23/Closed-Loop-SCS-simulation/actions/workflows/ci.yml)

Closed-loop spinal cord stimulators such as the Saluda Evoke record the evoked
compound action potential (ECAP) after each pulse and adjust the stimulus
current to hold it at a target. This repository contains:

- a **biophysical model** of that signal: a population of myelinated Aβ fibers
  in NEURON, stimulated by an extracellular field and recorded by a tripolar
  electrode;
- a **finite-element model** of the spinal canal that gives the stimulation
  field and the recording sensitivity for any thickness of the fluid layer
  between the lead and the cord;
- a **neural surrogate** that predicts fiber activation thresholds about 3,000
  times faster than the NEURON simulation it was trained on;
- a **closed-loop controller** that holds the ECAP at a target through posture
  changes, run against a fast simulator built from the other two.

| Component | Status |
|---|---|
| Fiber and ECAP model (`nerve_3D.py`) | Working, tested in CI |
| Neural surrogate (`surrogate/`) | Working, tested in CI |
| Finite-element field (`fem/`) | Working, checked against exact solutions, tested in CI |
| Original COMSOL field | Included, but the exported field cannot activate the fibers; superseded by `fem/` ([details](#known-limitations)) |
| Closed-loop controller (`control/`) | Working in simulation, tested in CI |
| MCP server (`scs_mcp/`) | Working, tested in CI |
| Comparison with human recordings (`validation/`) | Against published summary statistics from one study; agrees on how threshold changes with posture, not on how the ECAP grows |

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

These numbers use an analytic field (a point source in a homogeneous medium).
The absolute ECAP amplitudes have not been validated against recordings, and
the near-posture ECAP is larger both because more fibers fire and because the
recording contacts are closer to them. The finite-element model below replaces
this field with layered tissue.

### A layered field model

`fem/` solves the potential of one lead contact in a cross-section of the
spinal canal (cord, cerebrospinal fluid, dura, epidural tissue, bone) with
open-source tools, for 16 thicknesses of the fluid layer.

- **Checked against exact solutions:** 0.1% median error for a point source in
  uniform, direction-dependent and two-layer tissue. Mesh density, model
  length and grounding each change the result by under 0.6%.
- **The fluid layer shields the fibers.** At the same distance the layered
  field drives them 0.4 times as hard as a point source in a uniform medium.
  The first fibers fire at 4 mA with 2.0 mm of fluid and at 12 mA with 4.4 mm,
  against about 1 and 2.7 mA before. Patients' medians are 2.0 and 4.5 mA, so
  the model went from too excitable to not excitable enough.
- **One solve covers every electrode configuration.** The cross-section is the
  same at every level, so the field of any other contact is the same solution
  shifted along the lead.

Method, checks and limitations are in [fem/README.md](fem/README.md).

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
- On the finite-element fields, which it had never seen, its median error on
  the fiber population was 3.1%, with some cases off by 30%. Retraining with a
  quarter more data from those fields brought that to 0.10% with no loss on
  the original test sets, and cut the unseen-distance error above ten-fold
  ([fem/README.md](fem/README.md)).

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
- On a simulator built from the finite-element fields the result holds: 70% of
  pulses in the window with fixed current, 98% with feedback. The advantage of
  percentage steps over fixed steps is smaller there.
- An Inceptiv-style rule, which acts on ECAP thresholds instead of holding a
  target, is modelled on the same simulator. Programmed just below perception,
  as that device usually is, fixed current drives the ECAP above the
  discomfort level on 25% of pulses and the threshold rule on one pulse in
  3,000. Programmed
  above perception, holding a target keeps the ECAP steadier (99% of pulses in
  the window against 91%). The rule's structure is published; its step sizes
  are not, and are assumptions here.

This is a simulation on a synthetic posture scenario. Details, the comparison
with a simpler controller and the limitations are in
[control/README.md](control/README.md).

### Against human recordings

The model's posture effect was compared with ECAP growth curves from spinal
cord stimulation patients, seated and supine, published by Brucker-Hahn et al.
(*J Neural Eng* 2023).

| Near posture relative to far | Uniform medium | Finite-element model | Patients (12) |
|---|---|---|---|
| ECAP threshold | 64.7% lower | 68.1% lower | 65.7% lower (95% CI 59.1–73.0) |
| ECAP growth rate | 290% higher | 433% higher | 178.5% higher (95% CI 157.1–202.7) |

The finite-element column is for 4.4 against 2.0 mm of fluid, the pair used in
the paper's own model, which gives 71.9% lower and 232% higher.

![Rise in growth rate against drop in threshold for this model, the published model and patients](validation/results/posture_comparison.png)

- **The drop in threshold agrees** in both versions. The finite-element model
  is within 5 percentage points of the published model at all three pairs of
  fluid thickness, with nothing fitted.
- **The rise in growth rate is overstated in both.** The layered field was
  expected to fix this and did not. A fiber's recorded signal grows too fast as
  the cord approaches; the fiber model's brief action potential explains part
  of it, and the small block of fibers simulated is the untested lead for the
  rest.
- **Absolute growth rates improved:** 7 to 38 µV/mA in the finite-element
  model, inside the patients' range, against 80 to 311 before.
- **The fibers respond too quickly to pulse width** in both: a chronaxie of
  about 25 µs against a patient median of 258 µs.

This compares summary statistics from one paper, not raw recordings. Details
and what would fix each discrepancy are in
[validation/README.md](validation/README.md).

### Use it from an assistant

`scs_mcp/` wraps the simulator, the surrogate and the controllers as an
[MCP](https://modelcontextprotocol.io) server with six tools, so an assistant
such as Claude can run sweeps, find the current for a target ECAP or
recruitment, and test a controller by calling the model. It runs on the
finite-element simulator, with posture given as the thickness of the fluid
layer. For example, asked for a 90 µV ECAP it proposes 14.3 mA at baseline and
reports that the same current would give 142 µV if the fluid layer thinned by
0.5 mm. Setup and the
tool list are in [scs_mcp/README.md](scs_mcp/README.md). It is a research
simulation, not a tool for programming a real stimulator.

## How the model works

1. **Field.** The extracellular potential along each fiber for 1 mA of
   stimulus, from an analytic point source (`--field analytic`), the
   finite-element model (`--field fem`) or a COMSOL line export
   (`--field comsol`).
2. **Fibers.** 100 fibers at each of three electrode distances, or 20 at each
   of 15 sites in the dorsal columns with `--field fem`. Diameters are
   drawn from N(9, 1) µm limited to 6–12 µm. Each fiber is a chain of nodes of
   Ranvier with the Sweeney et al. (1987) mammalian sodium and leak currents
   (`sweeney.mod`), joined by perfectly insulated internodes 100 fiber
   diameters long.
3. **Stimulus.** The field is applied as a rectangular pulse and scaled by the
   stimulus current.
4. **Recording.** A tripolar electrode 35 mm from the stimulus records the
   centre contact minus the mean of two reference contacts. With the analytic
   field each node's membrane current is a point source in a homogeneous
   medium and the references are 4 mm either side; with `--field fem` the
   recording goes through the layered tissue by reciprocity and the references
   are the neighbouring contacts, 7 mm either side. The sum over fibers, scaled
   to 30,000 dorsal column fibers, is the ECAP; its amplitude is measured from
   the N1 trough to the P2 peak.

## Quick start

```bash
pip install -r requirements.txt
nrnivmodl                                              # compile sweeney.mod
pytest                                                 # 99 tests, under a minute
python nerve_3D.py --condition far --field analytic    # about 6 minutes
python nerve_3D.py --condition near --field analytic --save ecap_near.png
python nerve_3D.py --condition near --field fem --amp-ma -15   # layered field, about 6 minutes
python -m surrogate.train --reuse                      # re-evaluate the saved surrogate
python -m control.simulate                             # closed-loop experiment, about 2 minutes
python -m control.simulate --model fem                 # the same on the finite-element simulator
python -m control.inceptiv                             # Inceptiv-style threshold rule, about 2 minutes
python -m validation.compare_posture                   # comparison with human recordings, under a minute
python -m scs_mcp                                      # MCP server over stdio (see scs_mcp/README.md)
```

Add `--n-per-site 10` to `nerve_3D.py` for a run that takes seconds, and
`--help` for the other options. Commands for solving the fields, regenerating
the surrogate's dataset, retraining it and rebuilding the fast simulators are
in [fem/README.md](fem/README.md), [surrogate/README.md](surrogate/README.md)
and [control/README.md](control/README.md).

## Repository layout

| Path | Contents |
|---|---|
| `nerve_3D.py` | Fiber population, stimulation and ECAP recording |
| `sweeney.mod` | Node of Ranvier membrane mechanism for NEURON |
| `fem/` | Finite-element field model: solver, geometry, solved fields, retrained surrogate and write-up |
| `surrogate/` | Surrogate code, dataset, trained ensemble, results and write-up |
| `control/` | Fast ECAP simulator, controllers, posture scenario, results and write-up |
| `validation/` | Comparison with published human ECAP recordings, results and write-up |
| `scs_mcp/` | MCP server exposing the model as tools for an assistant |
| `tests/` | Physics checks for the model; tests for the field solver, surrogate, controller, comparison and MCP server |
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
  The open-source model in `fem/` replaces it, with a long domain and short
  contacts on an insulating lead. The COMSOL file itself is unchanged.
- **The finite-element anatomy is schematic** and its tissue conductivities
  were not checked against their sources. See [fem/README.md](fem/README.md).
- **The controller is tested in simulation only,** on a synthetic posture
  scenario with idealized ECAP measurements. It is not the Evoke's algorithm,
  and the threshold rule is not the Inceptiv's: only that rule's structure is
  published.
- **The headline numbers still use the uniform medium.** The finite-element
  versions of the simulator, the closed-loop run and the patient comparison
  are reported alongside, not in place of them. The MCP server uses the
  finite-element simulator.
- **Simplified fibers.** Single-compartment nodes and ideal myelin, not a
  double-cable model such as MRG. The Sweeney parameters match the reference
  implementation in Duke's `dendra-models`, but the membrane responds too
  quickly to pulse width (chronaxie about 25 µs against 258 µs in patients).
- **ECAPs are too large and too sensitive to distance** compared with patient
  recordings, in the finite-element model as well as the uniform medium.
- **Thresholds are off in both directions:** about half the patients' in the
  uniform medium, 2 to 3 times the patients' in the finite-element model.
- **One pulse shape.** Monophasic and rectangular; clinical pulses are
  biphasic or triphasic.

## Background

This started as a course project on the Evoke system. The modeling section of
the original report, including the description of the COMSOL geometry and
boundary conditions, is in [docs/original_report.md](docs/original_report.md).
Its ECAP values came from an earlier version of the code in which the fibers
had no ion channels, and are superseded by the results above.
