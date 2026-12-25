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
- a **calibration to published patient recordings** that the surrogate makes
  possible, with a held-out test that neither of two fiber models passes and
  one comes much closer to;
- a **closed-loop controller** that holds the ECAP at a target through posture
  changes, run against a fast simulator at the calibrated parameters.

| Component | Status |
|---|---|
| Fiber and ECAP model (`nerve_3D.py`) | Working, tested in CI |
| Neural surrogate (`surrogate/`) | Working, tested in CI |
| Finite-element field (`fem/`) | Working, checked against exact solutions, tested in CI |
| Original COMSOL field | Included, but the exported field cannot activate the fibers; superseded by `fem/` ([details](#known-limitations)) |
| Closed-loop controller (`control/`) | Working in simulation, tested in CI |
| MCP server (`scs_mcp/`) | Working, tested in CI |
| MRG fiber model (`mrg/`) | Working, checked for velocity, spike shape and time step, tested in CI; not checked against the original code |
| Comparison with human recordings (`validation/`) | Against published summary statistics from one study. Calibrated, the model fits the posture data and puts the cord's movement at about 2 mm. Its pulse-width response, which was not fitted, is twice too slow with the MRG fiber and ten times too fast with the Sweeney fiber |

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

### Against human recordings

The model was compared with ECAP growth curves from spinal cord stimulation
patients, seated and supine, published by Brucker-Hahn et al. (*J Neural Eng*
2023), in stages that each change one thing.

**1. Calibrated to the patients, the model fits the posture data and says
how far the cord moves. It does not predict the pulse-width response.** Five
things are unknown for the patients (the thickness of the fluid layer in
each posture, how many fibers there are and of what sizes, the pulse width).
All 1.4 million combinations on a grid were scored against four published
numbers, with the patients' electrodes and biphasic pulse. That takes 1.6
million fiber thresholds: 64 days of NEURON for the MRG fiber, 11 minutes
with the surrogate.

![Model over patients for four fitted numbers and two predicted ones, for both fiber models](validation/results/calibration.png)

| | Patients | Sweeney fiber | MRG fiber |
|---|---|---|---|
| Fitted: four posture numbers | | all within 1.8 standard errors | all within 1.2 |
| Inferred: thinning of the fluid layer on lying down | | 1.7 mm (1.4 to 1.9) | 2.2 mm (1.8 to 2.5) |
| Predicted: chronaxie | 258 µs | 23 µs | 552 µs |
| Predicted: rheobase | 1.6 mA | 4.0 mA | 0.8 mA |

- **The data pin down how far the cord moves:** about 2 mm, whichever fiber
  model, pulse shape or fiber population is used.
- **Neither fiber model predicts the pulse-width response.** The MRG fiber
  is twice too slow and inside the patients' range; the Sweeney fiber is
  eleven times too fast and outside it. The published model, also MRG-based,
  is at 669 µs.
- **The pulse shape decides that test.** With a single cathodic phase the
  MRG prediction was 363 µs and looked like agreement. The patients' pulse
  has a second phase, which raises MRG thresholds by 6% to 18% depending on
  pulse width and does nothing to the Sweeney fiber.
- **The recordings cannot count the fibers; histology can.** Acceptable fits
  exist from 20,000 fibers to 800,000, because only the largest fibers fire
  below the discomfort level. Two published readings of the one histological
  study narrow that to 80,000 to 250,000, the model still fits, and the
  posture data then favour the MRG fiber 13 to 1.

![Best fit at each fiber count and diameter mix, with the range histology allows](validation/results/calibration_population.png)

**2. Without fitting, the growth-rate change with posture is still too
large, and the fiber population was most of the reason.**

![Narrow against wide fiber population for each fiber model and electrode configuration](validation/results/population_variants.png)

| Fluid layer thinning from 4.4 to 2.0 mm | ECAP threshold | ECAP growth rate |
|---|---|---|
| Finite-element model as first built (small block of similar fibers) | 68% lower | 433% higher |
| Fibers of 6 to 16 µm across the dorsal half of the cord | 69% lower | 212% higher |
| The same with the patients' electrodes (guarded cathode) | 70% lower | 357% higher |
| The same with the MRG fiber | 67% lower | 272% higher |
| Published model | 72% lower | 232% higher |
| Patients, seated to supine (12) | 66% lower (95% CI 59 to 73) | 179% higher (95% CI 157 to 203) |

- **The drop in threshold agrees** in every version, with nothing fitted.
- **A realistic fiber population removes half or more of the growth-rate
  excess** in every version. The first version simulated a small block of
  near-identical fibers.
- **The match at 212% was partly luck:** it used one cathode. With the
  guarded cathode the patients had, the excess returns, and the MRG fiber
  removes about two thirds of it.
- **Two explanations for the rest were tested and ruled out.** The biphasic
  pulse changes the rise by about 1%. The diameter mix from histology makes
  it larger (367% to 402%), not smaller.
- **The calibration puts this in proportion:** the model reproduces the
  patients' 179% with the cord moving 2.0 to 2.2 mm. The 2.4 mm of this
  table is the published model's assumption, not a measurement.

This compares summary statistics from one paper, not raw recordings. The
earlier stages (uniform medium, layered field), every check, and what is
still open are in [validation/README.md](validation/README.md).

### Closing the loop

A controller adjusts the current after every pulse to hold the ECAP at its
target. It was run on the calibrated model: the target is half the patients'
median ECAP at discomfort, and the patient lies down, gets up, coughs and
walks over 60 seconds.

![CSF thickness, stimulus current, ECAP and recruitment with and without feedback, on the calibrated model](control/results/calibrated/closed_loop.png)

| Calibrated model, 3,000 pulses | Fixed current | Closed loop |
|---|---|---|
| Pulses above the patients' discomfort-level ECAP | 30% | 0.2% |
| Pulses within ±20% of the target ECAP | 28% | 77% |
| RMS ECAP error | 1,103% | 21% |
| The same over 200 draws from the calibration (90% interval) | 500% to 1,253% | 16% to 21% |

- **Lying down at a fixed current takes the ECAP from 10 µV to over
  200 µV,** ten times the discomfort level. The loop cuts the current from
  4.2 to 1.3 mA and holds the target.
- **The conclusion survives the calibration's uncertainty.** Over 200
  parameter sets drawn from the posterior, fixed current is above the
  discomfort level on 28% to 31% of pulses and the closed loop on 0% to
  0.2% (90% intervals).
- **On the patients' scale the loop is limited by measurement noise.** ECAPs
  are a few microvolts, so an assumed 2 µV of noise per pulse is a fifth of
  the target. Without noise the error is 16%; with 5 µV it is 36% and the
  best gain falls from 1.3 to 0.3.
- **The controller changes the current by a percentage, not by a fixed
  amount.** Across postures the ECAP's growth per mA varies 6-fold, its
  growth per percentage change 1.5-fold, so one gain suits every posture.
- **The full model is too slow for this.** An MRG run of all fibers takes
  about an hour per pulse on eight cores, so the controller runs against a fast simulator
  built from the surrogate and stored single-fiber waveforms. Before the
  calibration's fiber numbers and pulse-shape factor are applied, it matches
  the full model's ECAP within 1.3% at two operating points.

The controller was developed on two earlier models, where the same scenario
gives 62% of pulses in the window with fixed current and 99% with feedback
(uniform medium), and 70% and 98% (first finite-element simulator). Those
used ECAPs of 100 µV and more, where noise does not limit the loop.

An Inceptiv-style rule, which acts on ECAP thresholds instead of holding a
target, is modelled on the earlier finite-element simulator. Programmed just
below perception, as that device usually is, fixed current drives the ECAP
above the discomfort level on 25% of pulses and the threshold rule on one
pulse in 3,000. The rule's structure is published; its step sizes are not,
and are assumptions here.

This is a simulation on a synthetic posture scenario. Details, the comparison
with a simpler controller and the limitations are in
[control/README.md](control/README.md).

### Use it from an assistant

`scs_mcp/` wraps the calibrated simulator, the MRG surrogate and the
controllers as an [MCP](https://modelcontextprotocol.io) server with six
tools, so an assistant such as Claude can run sweeps, find the current for a
target ECAP or recruitment, and test a controller by calling the model.
Posture is given as the thickness of the fluid layer. For example, asked for
a 10 µV ECAP it proposes 4.25 mA when seated, 88% of the current that
reaches the discomfort level, and reports that the same current would give
28 µV if the fluid layer thinned by 0.5 mm. Setup and the tool list are in
[scs_mcp/README.md](scs_mcp/README.md). It is a research simulation, not a
tool for programming a real stimulator.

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
   diameters long. The comparison with patients also uses 1,410 fibers of 6
   to 15.9 µm across the dorsal half of the cord, and the MRG double-cable
   fiber ([mrg/](mrg/README.md)).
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
nrnivmodl                                              # compile sweeney.mod and axnode.mod
pytest                                                 # 169 tests, about a minute and a half
python nerve_3D.py --condition far --field analytic    # about 6 minutes
python nerve_3D.py --condition near --field analytic --save ecap_near.png
python nerve_3D.py --condition near --field fem --amp-ma -15   # layered field, about 6 minutes
python -m surrogate.train --reuse                      # re-evaluate the saved surrogate
python -m control.simulate                             # closed-loop experiment, about 2 minutes
python -m control.simulate --model fem                 # the same on the finite-element simulator
python -m control.simulate --model calibrated          # the same on the calibrated simulator, about 15 minutes
python -m control.inceptiv                             # Inceptiv-style threshold rule, about 2 minutes
python -m validation.compare_posture                   # comparison with human recordings, under a minute
python -m validation.population                        # the same for four fiber populations, about a minute
python -m validation.calibrate --model mrg --reuse     # calibration to the patients from the stored table
python -m scs_mcp                                      # MCP server over stdio (see scs_mcp/README.md)
```

Add `--n-per-site 10` to `nerve_3D.py` for a run that takes seconds, and
`--help` for the other options. Commands for solving the fields, regenerating
the surrogate's dataset, retraining it and rebuilding the fast simulators are
in [fem/README.md](fem/README.md), [surrogate/README.md](surrogate/README.md),
[control/README.md](control/README.md), [mrg/README.md](mrg/README.md) and
[validation/README.md](validation/README.md).

## Repository layout

| Path | Contents |
|---|---|
| `nerve_3D.py` | Fiber population, stimulation and ECAP recording |
| `sweeney.mod` | Node of Ranvier membrane mechanism for NEURON (Sweeney fiber) |
| `mrg/`, `axnode.mod` | MRG double-cable fiber, its checks, its surrogate and write-up |
| `fiber_models.py` | Switch between the two fiber models |
| `fem/` | Finite-element field model: solver, geometry, solved fields, retrained surrogate and write-up |
| `surrogate/` | Surrogate code, dataset, trained ensemble, results and write-up |
| `control/` | Fast ECAP simulators (including the calibrated one), controllers, posture scenario, results and write-up |
| `validation/` | Comparison with published human ECAP recordings, the fiber-population test, the calibration, the pulse-shape test, the histology, results and write-up |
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
  scenario with idealized ECAP measurements and an assumed noise level. It
  is not the Evoke's algorithm, and the threshold rule is not the
  Inceptiv's: only that rule's structure is published. The threshold-rule
  experiment still runs on the earlier finite-element simulator.
- **Three generations of model.** The first results (the two postures, the
  surrogate's test sets, the first controller table) use a uniform medium
  and a small block of Sweeney fibers, where thresholds are about half the
  patients' and ECAPs far too large. The calibrated model supersedes them
  for anything on the patients' scale; they are kept because the surrogate
  and the controller design were developed on them.
- **The pulse-width response is not reproduced.** Chronaxie of the ECAP
  threshold: 23 µs with the Sweeney fiber, 552 µs with MRG, 258 µs in
  patients. The Sweeney parameters match the reference implementation in
  Duke's `dendra-models`; the MRG fiber was not checked number for number
  against its original code.
- **The growth-rate change with posture is overstated unless fitted:** 272%
  to 402% depending on the fiber population, against 232% in the published
  model for the same movement. See
  [validation/README.md](validation/README.md#the-growth-rate-rise-without-fitting).
- **The calibration fits four numbers with five unknowns,** so the fit is
  not the evidence. All numbers are medians from one study, and the
  calibrated model is fitted only up to the discomfort level.
- **The fiber count rests on second-hand histology:** two modelling papers'
  readings of one study, which differ threefold. The primary paper was not
  read.
- **The second phase of the pulse is a measured factor,** not simulated for
  every fiber, and the surrogates know the cathodic phase only.

## Background

This started as a course project on the Evoke system. The modeling section of
the original report, including the description of the COMSOL geometry and
boundary conditions, is in [docs/original_report.md](docs/original_report.md).
Its ECAP values came from an earlier version of the code in which the fibers
had no ion channels, and are superseded by the results above.
