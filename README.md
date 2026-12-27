# Closed-loop spinal cord stimulation: a calibrated ECAP model, its neural surrogates and a controller

[![CI](https://github.com/SurajDhulipalla23/Closed-Loop-SCS-simulation/actions/workflows/ci.yml/badge.svg)](https://github.com/SurajDhulipalla23/Closed-Loop-SCS-simulation/actions/workflows/ci.yml)

Closed-loop spinal cord stimulators record the evoked compound action
potential (ECAP) after every pulse and adjust the current to hold it steady
while the cord moves. This repository models that signal from the electric
field to the nerve fibers and calibrates it to published patient recordings,
using neural surrogates that match NEURON within 0.45% and cut the
calibration from over 100 days to under half an hour. The calibrated model
finds that the cord moves about 2 mm on lying down, and it fails a held-out
test: its response to pulse width is 1.7 times too slow. Flow-matching
posterior estimation agrees with the exhaustive calibration (interval ends
within 4% of their width), a feedback controller cuts the pulses above the
patients' discomfort level from 30% to 0.1% in simulation, and Claude
answers 18 of 18 benchmark questions through the model's MCP server. One
command reprints the headline numbers, and 212 tests run in CI.

![Animated overview: the cord moving with posture, the model, its surrogates, the calibration, the closed loop and the assistant benchmark](docs/video/overview.gif)

The overview above, drawn from the stored results by
[docs/video/make_video.py](docs/video/make_video.py); the same at full
resolution: [overview.mp4](docs/video/overview.mp4).

## The result

![Model over patients for four fitted numbers and two held-out ones, for three fiber models](validation/results/calibration.png)

Three models of the nerve fiber were each calibrated to four published
numbers from patients (Brucker-Hahn et al., *J Neural Eng* 2023): the ECAP
threshold and growth rate when seated, and how each changes on lying down.
Every one of 1.4 million combinations of five unknowns was scored. Two more
published numbers, the response to pulse width, were held back as the test.

| | Patients | Sweeney fiber | MRG fiber | MRG fiber, sensory variant |
|---|---|---|---|---|
| Fitted: worst of the four posture numbers | | 1.8 standard errors off | 1.2 | 0.5 |
| Inferred: thinning of the fluid layer on lying down | | 1.7 mm (1.4 to 1.9) | 2.1 mm (1.8 to 2.4) | 2.1 mm (1.8 to 2.4) |
| Held out: chronaxie | 258 µs | 23 µs | 551 µs | 438 µs |
| Held out: rheobase | 1.6 mA | 4.0 mA | 0.8 mA | 0.9 mA |

- **What the recordings determine: the cord moves about 2 mm** towards the
  lead on lying down. That holds for every fiber model, pulse shape and
  fiber population tried, with a 90% interval under 1 mm wide.
- **What the model gets wrong: the response to pulse width.** The simplest
  fiber is eleven times too fast. The MRG fiber is twice too slow, as the
  published model built on it is (669 µs). Its sensory variant closes about
  a third of that gap and is still 1.7 times too slow: 2.0 standard errors
  from the patients' median. This is a negative result, stated as one.
- **What made it possible: a surrogate.** The calibration needs 1.6 million
  fiber thresholds per fiber model, 110 to 140 days of NEURON. A network
  trained on 4,000 to 7,000 NEURON thresholds does it in 13 to 26 minutes,
  within 0.45% of NEURON on fibers it never saw.
- **What nearly went wrong: a surrogate.** A network that was within 1% on
  thresholds, but had never seen the patients' electrode configuration,
  moved the held-out prediction by 90 µs, because that prediction depends
  on a ratio of thresholds. A check in NEURON caught it; 1,500 simulations
  of the calibration's own fibers fixed it.

Method, every check and what is still open:
[validation/README.md](validation/README.md).

## What is in here

| Part | Result |
|---|---|
| **Field** ([fem/](fem/README.md)) | Finite-element model of the spinal canal with an epidural lead, in open-source tools. 0.1% median error against exact solutions. |
| **Fibers** ([mrg/](mrg/README.md)) | Three fiber models in NEURON: Sweeney, MRG (double cable) and its sensory variant (Gaines et al. 2018), each checked for conduction velocity, spike shape and time step. |
| **Surrogates** ([surrogate/](surrogate/README.md), [mrg/](mrg/README.md#the-surrogate-retrained)) | CNN ensembles that predict a fiber's threshold from the field along it, thousands of times faster than NEURON. Median error under 1% on held-out cases and 0.9% to 2.3% on an electrode configuration never trained on. Far outside the trained distances the error is 4.5%, and the ensemble's spread flags it. 90 simulations already give 1.5%; more of them remove the large errors. |
| **Calibration** ([validation/](validation/README.md#calibration-to-the-patients)) | The table above. With the fiber count bounded by histology, the posture data favour the two MRG fibers over the Sweeney fiber 14 and 22 to 1. |
| **Inference** ([validation/](validation/README.md#the-same-posterior-from-a-neural-estimator)) | Flow-matching posterior estimation matches the exact posterior (interval ends within 4% of their width, calibrated coverage on 1,000 synthetic patients) once it has 30,000 simulations. No saving at five unknowns; it shows that one patient's recording pins down the cord's movement and little else. |
| **Closed loop** ([control/](control/README.md#on-the-calibrated-model)) | On the calibrated simulator, a fixed current puts the ECAP above the patients' discomfort level on 30% of pulses through a posture scenario; the controller on 0.1%. Holds over 200 draws from the calibration's posterior. |
| **Assistant tools** ([scs_mcp/](scs_mcp/README.md)) | The calibrated simulator as an MCP server with six tools. On 18 questions with reference answers from the model, Claude with the tools gets 18, every numeric answer within 0.2%; from the model's description alone it gets 15 within tolerance, with a median error of 2.3% and a largest of 43%. |

![CSF thickness, stimulus current, ECAP and recruitment with and without feedback, on the calibrated model](control/results/calibrated/closed_loop.png)

## Reproduce

```bash
pip install -r requirements.txt     # pinned versions, Python 3.12
nrnivmodl                           # compile the NEURON mechanisms
python reproduce.py                 # the headline tables from the stored feature tables: about 25 minutes, no NEURON
python reproduce.py --quick         # the calibration only: under 2 minutes
pytest                              # 212 tests, about 3 minutes
```

`reproduce.py` re-runs the calibration of all three fiber models, the neural
posterior estimation and the closed loop, and prints the numbers above next
to the patients'. Everything upstream (solving the fields, the NEURON
thresholds, training the surrogates, the agent benchmark) has its own
command in the README of its folder.

## Layout

| Path | Contents |
|---|---|
| `nerve_3D.py`, `fiber_models.py`, `*.mod` | Fiber population, stimulation and ECAP recording in NEURON; the switch between fiber models; membrane mechanisms |
| `fem/` | Finite-element field: solver, geometry, solved fields |
| `mrg/` | MRG fiber and its sensory variant, their checks and their surrogates |
| `surrogate/` | Surrogate code, the first dataset and ensemble |
| `validation/` | Comparison with patient recordings: populations, calibration, pulse shape, histology, neural posterior estimation |
| `control/` | Fast ECAP simulators (including the calibrated one), controllers, posture scenario |
| `scs_mcp/` | MCP server and the agent benchmark |
| `tests/` | Physics checks and tests for every part above; run in CI |
| `docs/` | [How the model got here](docs/development.md); the original course report; the overview video and the script that draws it |
| `comsol/`, `legacy/` | The original COMSOL model and coursework scripts, kept for the record; superseded |

## Limits

- **One study, summary statistics.** Every patient number is a median from
  Brucker-Hahn et al. (2023); the raw recordings are not public. The model
  stands for a median patient.
- **Four numbers, five unknowns.** The fit is not the evidence. The evidence
  is what the fit determines anyway (the cord's movement), the held-out
  pulse-width test (failed), and the comparison between fiber models.
- **The fiber count rests on second-hand histology:** two modelling papers'
  readings of one study, which differ threefold. The primary paper was not
  read.
- **Not checked against original code.** The MRG fiber and its sensory
  variant were implemented from the papers. The tissue conductivities of
  the field model were not checked against their sources.
- **Without fitting, the growth-rate change with posture is overstated:**
  272% to 465% depending on fiber and population, against 232% in the
  published model for the same movement.
- **The controller is tested in simulation only,** on a synthetic posture
  scenario with an assumed measurement noise. It is not the algorithm of
  any device.
- **Research code.** Not a medical device and not for programming one.

## Background

This started as a course project on the Evoke system and went through three
generations of model. The path, with the results of each stage, is in
[docs/development.md](docs/development.md).
