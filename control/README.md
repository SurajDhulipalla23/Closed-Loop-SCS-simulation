# Closed-loop ECAP control

A feedback controller that adjusts the stimulus current after every pulse to
hold the ECAP at a target while the spinal cord moves relative to the lead,
compared with ordinary fixed-current stimulation.

![The scenario on the calibrated simulator: CSF thickness, stimulus current, ECAP and recruitment with and without feedback](results/calibrated/closed_loop.png)

The controller was developed on two earlier models (the next sections) and
then run on the model [calibrated to patient recordings](#on-the-calibrated-model),
shown above. On that model a fixed current puts the ECAP above the patients'
discomfort level on 30% of pulses, and the closed loop on 0.1%.

## Results

![Lead distance, stimulus current, ECAP and recruitment with and without feedback](results/closed_loop.png)

These first results use a uniform medium and a small block of Sweeney
fibers. Currents and ECAPs are not on the patients' scale.

One 60-second scenario at 50 pulses per second (3,000 pulses): the patient lies
down, gets up, coughs and walks, with breathing and heartbeat throughout. The
current is programmed at 5.5 mA in the baseline posture, which gives the target
ECAP of 191 µV with 59% of fibers recruited.

| | Fixed current | Fixed-step controller | Proportional-step controller |
|---|---|---|---|
| Pulses within ±20% of target | 62.3% | 92.0% | **99.0%** |
| Pulses above 150% of target | 28.2% | 0.2% | **0.1%** |
| RMS ECAP error | 104% | 10.6% | **7.5%** |
| ECAP range | 128–642 µV | 105–308 µV | 100–297 µV |
| Current range | 5.5 mA | 1.1–6.6 mA | 1.2–7.0 mA |
| Fibers recruited | 35–100% | 5–75% | 9–73% |

- **Fixed current overstimulates when the cord moves closer.** Lying down
  triples the ECAP and recruits every fiber.
- **Feedback removes almost all of it.** The proportional-step controller keeps
  the ECAP in the window on 99% of pulses.
- **The cough is too fast to reject fully.** It lasts about ten pulses and the
  controller is always one pulse behind, so the ECAP still swings between 100
  and 297 µV around it.
- **A constant ECAP is not a constant recruitment.** With the cord close, the
  recording contacts are close too and every fiber produces a larger signal, so
  the controller reaches the same ECAP with about 15% of fibers instead of 59%.
  Whether the ECAP or the recruited fraction is the right thing to hold is a
  clinical question this model cannot answer. The size of this effect is
  overstated: a published model with tissue layers finds a ratio of about 2
  where this one finds about 6 (see [validation/README.md](../validation/README.md)).

## Two controllers

Both are integral controllers: each pulse, they move the current in the
direction that reduces the ECAP error.

- **Fixed step.** The current changes by an amount in mA proportional to the
  error. The ECAP grows about five times more steeply per mA with the cord at
  3.5 mm than at 5.4 mm (253 versus 50 µV/mA), so a step sized for one posture
  is too timid or too violent for the other.
- **Proportional step.** The current changes by a percentage proportional to
  the error. A closer cord needs less current and responds more steeply, and
  the two effects nearly cancel: the ECAP's growth per relative change in
  current varies by only about a third across the same postures (339 to
  456 µV). One gain then suits every posture.

![RMS ECAP error against loop gain for both controllers](results/gain_sweep.png)

The gain sweep shows the consequence. The proportional-step controller keeps
the RMS error under 10% for any gain from 0.25 to 1.25. The fixed-step
controller is at its best (10.6%) only near a gain of 0.25 and degrades quickly
above 0.3, because a gain that is moderate in the baseline posture is too high
once the patient lies down.

The comparison favours the baseline: the fixed-step result uses the best gain
found by the sweep on this scenario, while the proportional-step gain (0.5) was
fixed beforehand. Its own best gain is 0.7, with 7.2% error.

## The fast simulator

The full model in `nerve_3D.py` takes about six minutes per pulse. The
controller runs against a simulator that takes about half a millisecond
(`plant.py`):

1. **Which fibers fire** comes from the neural surrogate: thresholds for all
   300 fibers on a grid of distances, 12,300 predictions in seconds.
2. **What each firing fiber contributes** is a single-fiber waveform recorded
   once in NEURON and stored on a grid of recording distances.
3. **When it fires** is a delay measured in NEURON as a function of distance
   and of how far above threshold the stimulus is, applied as a time shift.

The ECAP is the sum of the shifted waveforms of the fibers that fire. Against
full `nerve_3D.py` runs at five operating points:

| Posture | Current | Fibers firing (simulator / full model) | ECAP (simulator / full model) | Error |
|---|---|---|---|---|
| Far | 4.5 mA | 106 / 106 | 152.8 / 145.5 µV | +5.0% |
| Far | 6.0 mA | 214 / 214 | 232.9 / 229.6 µV | +1.4% |
| Far | 8.0 mA | 283 / 283 | 271.7 / 271.3 µV | +0.1% |
| Near | 2.0 mA | 131 / 131 | 325.2 / 334.1 µV | −2.7% |
| Near | 6.0 mA | 300 / 300 | 602.1 / 606.1 µV | −0.7% |

Step 3 matters. Without the firing delay the simulator overstated the
far-posture ECAP by 26–34%, because fibers driven just above threshold fire
later and their signals add up less coherently.

## On the finite-element model

The same experiment on a simulator built from the layered field of
[fem/](../fem/README.md) (`plant_fem.py`). Posture is the dorsal CSF
thickness: 3.2 mm at baseline and 2.0 mm lying down, the reference and supine
values of the published model, with the smaller movements scaled to match.
The current is programmed at 1.2 times the current that recruits 10% of the
fibers (13.4 mA), which gives a target ECAP of 88 µV with 21% of fibers
recruited.

| | Fixed current | Fixed-step controller | Proportional-step controller |
|---|---|---|---|
| Pulses within ±20% of target | 69.5% | 96.7% | **97.6%** |
| Pulses above 150% of target | 25.6% | 0.1% | **0.0%** |
| RMS ECAP error | 83% | 7.6% | **7.1%** |
| ECAP range | 62–254 µV | 50–138 µV | 54–113 µV |
| Current range | 13.4 mA | 5.3–15.7 mA | 5.2–17.4 mA |
| Fibers recruited | 13–52% | 5–28% | 5–29% |

![The same scenario on the finite-element simulator](results/fem/closed_loop.png)

- **The main result holds.** Fixed current overstimulates on a quarter of the
  pulses; feedback removes it.
- **The case for percentage steps is weaker here.** Between 3.5 and 2.0 mm of
  CSF the ECAP's growth per mA varies 8-fold and its growth per relative
  change in current 2.8-fold, against 5-fold and 1.3-fold between the uniform
  medium's two postures. The proportional-step controller still tolerates a wider
  range of gains (RMS error under 10% from 0.1 to 0.7, against 0.05 to 0.3),
  but a well-tuned fixed-step controller is nearly as good.
- **More jitter when lying down.** There the target is reached with about 9%
  of the fibers, 27 of the 300 simulated, so each fiber switching on or off
  moves the ECAP by several percent.
- **The simulator is accurate.** Against full `nerve_3D.py --field fem` runs
  at six operating points (three CSF thicknesses, two currents each) the
  number of fibers firing agrees within one and the ECAP within 1.2%.

## On the calibrated model

The same scenario on the simulator at the parameters the calibration to
patient recordings gives
([validation/README.md](../validation/README.md#calibration-to-the-patients)):
sensory MRG fibers across the dorsal half of the cord, guarded cathode,
bipolar recording, the patients' biphasic pulse (200 µs per phase), 248,000
fibers with numbers falling 63% per µm of diameter, and a dorsal CSF
thickness of 4.1 mm seated and 2.0 mm lying down (`calibrated.py`). Nothing
about the setup is borrowed from a published model any more:

- **Target:** half the patients' median ECAP at discomfort, 9.7 µV.
- **Programmed current:** the one that gives it when seated, 4.5 mA, 85% of
  the current that reaches discomfort.
- **Measurement noise:** 2 µV per pulse. This is an assumption, and it is a
  fifth of the target.

| | Fixed current | Fixed-step controller | Proportional-step controller |
|---|---|---|---|
| Pulses above the discomfort-level ECAP (19.4 µV) | 29.9% | 0.1% | **0.1%** |
| Pulses within ±20% of target | 25.6% | 72.8% | **78.5%** |
| RMS ECAP error | 1,116% | 23.3% | **20.8%** |
| ECAP range | 2–301 µV | 1–21 µV | 1–24 µV |
| Current range | 4.5 mA | 1.2–5.7 mA | 1.3–5.8 mA |
| Fibers recruited | 0–17% | 0–0.6% | 0–0.6% |

- **Lying down at a fixed current is far worse here than in the earlier
  models.** The ECAP goes from 10 µV to over 230 µV, twelve times the
  discomfort level, because the calibrated cord moves 2.1 mm and the ECAP
  threshold falls from 3.6 to 1.2 mA, well under the programmed 4.5 mA.
  Sizes above the discomfort level are an extrapolation: the calibration
  fits the growth curve only up to it.
- **Feedback removes it.** The loop takes the current down to 1.5 mA and
  the ECAP stays at the target.
- **The loop is now limited by noise, not by speed.** On this model ECAPs
  are a few microvolts, so a 2 µV measurement error is a 20% error. The
  controller has to average, which means a lower gain:

| Measurement noise per pulse | 0 µV | 1 µV | 2 µV | 5 µV |
|---|---|---|---|---|
| Best gain | 1.9 | 1.1 | 0.7 | 0.3 |
| RMS ECAP error at the gain used, 0.5 | 17.2% | 18.3% | 20.8% | 33.5% |

- **The gain used is not tuned to this model.** It is the 0.5 chosen on the
  first model. The best gain here at 2 µV is 0.7, which gives 19.3%.
- **Walking is the hard case.** The cord moves at about 2 Hz and the
  low-gain loop only partly follows: the ECAP swings between about 4 and
  16 µV with feedback, against 2 and 24 µV without.
- **Percentage steps suit every posture again.** From 4.7 to 1.8 mm of CSF
  the ECAP's growth per mA varies 4.8-fold and its growth per relative
  change in current 1.2-fold. The fixed-step controller keeps its error
  under 30% for gains of 0.2 to 0.65 only; the proportional-step controller
  from 0.25 to 1.4.
- **A constant ECAP is not a constant number of fibers, but the difference
  is two-fold, not six-fold:** 0.26% of them seated and 0.13% lying down,
  about 630 and 310 fibers. The six-fold difference of the first model does
  not survive the layered field and the bipolar recording.

### Over the uncertainty of the calibration

The calibration does not give one set of parameters but a distribution. The
scenario was repeated on 200 simulators drawn from it, each with its own
postures, fiber population, pulse width, programmed current and loop slope:

| Median over 200 draws (90% interval) | Fixed current | Proportional-step controller |
|---|---|---|
| Pulses above the discomfort-level ECAP | 29.3% (27.3 to 32.4) | 0.1% (0.0 to 0.2) |
| Pulses within ±20% of target | 32% (17 to 51) | 80% (73 to 85) |
| RMS ECAP error | 709% (388 to 1,261) | 18% (16 to 23) |

The conclusion does not depend on where in the calibrated range the patient
sits. The size of the overshoot at a fixed current does: it varies 3-fold.

### Which fiber model

The calibrated simulator changed fiber model once: it was built on the MRG
fiber, and is now on the sensory variant, which fits the patients slightly
better. The closed-loop numbers barely moved (fixed current above the
discomfort level on 30.2% of pulses then, 29.9% now; the loop's RMS error
20.7% then, 20.8% now), because both are fitted to the same posture data.
Setting `MODEL = "mrg"` in `calibrated.py` and rebuilding gives the simulator on the MRG fiber.

![Gain sweep on the calibrated simulator](results/calibrated/gain_sweep.png)

## An Inceptiv-style loop

The controllers above hold a target ECAP, the principle of Saluda's Evoke.
Medtronic's Inceptiv is described differently: it watches for the ECAP to
cross thresholds. `inceptiv.py` models that rule on the finite-element
simulator and compares it with the others.

**This is not Medtronic's algorithm.** The published descriptions give its
structure and how patients were programmed. They do not give its step sizes,
which are assumptions here.

| | Value | Source |
|---|---|---|
| Sensing | Every pulse, 50 per second | Published |
| Rule | ECAP above an upper threshold: lower the current. Below a lower threshold: raise it back to the programmed setting. In between: hold | Published |
| Lead | Eight 3 mm contacts, 4 mm apart | Medtronic's compact 1x8 lead; the lead a patient has varies |
| Stimulation | Guarded cathode | Published, for the research system that preceded the device |
| Recording | The two contacts at the far end of the lead, 35 and 42 mm from the cathode | Published, same system |
| Perception threshold | The ECAP threshold: 6.8 mA at baseline | Published: the two agree within 0.5 dB |
| Discomfort threshold | 1.3 times perception: 8.9 mA, an ECAP of 55 µV | Published average |
| Programmed current | 0.89 times perception: 6.1 mA | Published average |
| Upper threshold | The ECAP midway between perception and discomfort: 20 µV | **Assumption** |
| Lower threshold | Half the upper: 10 µV | **Assumption** |
| Step down, step up | 5% and 1% of the programmed current per pulse | **Assumption**; published only as "rapid" down, "gradual" up, and programmable |
| Pulse | 0.1 ms, one phase | The device's is biphasic |

### Programmed just below perception

This is how the device is most often programmed. There is no ECAP at rest, so
there is nothing for a target-holding controller to hold; the threshold rule
needs none.

| | Fixed current | Threshold rule |
|---|---|---|
| Pulses with the ECAP above the discomfort level | 25.0% | **0.03%** (one pulse, in the cough) |
| Largest ECAP | 232 µV | 55 µV |
| Most fibers recruited | 20.7% | 3.3% |
| Pulses at the programmed current | 100% | 72.4% |
| Lowest current | 6.1 mA | 3.2 mA |

![Posture, current and ECAP when programmed below perception](results/inceptiv/below_perception.png)

- **Fixed current is silent at rest and far too strong lying down.** The same
  6.1 mA that recruits nothing at 3.2 mm of CSF recruits a fifth of the fibers
  at 2.0 mm, with an ECAP four times the discomfort level.
- **The threshold rule removes it.** It cuts the current by up to 48% while the
  patient lies down and during the cough, and holds the ECAP between its two
  thresholds. One pulse of 3,000, at the start of the cough, exceeds the
  discomfort level.
- **It gives the current back.** The programmed current is delivered on 72% of
  pulses; the rest are the 16 seconds lying down and the second after the
  cough.
- **The step sizes barely matter here.** Across 25 combinations (1 to 20% down,
  0.25 to 5% up) the ECAP is above the discomfort level on at most 0.2% of
  pulses, and the programmed current is delivered on 63 to 74%.

### Programmed above perception

The same scenario with the current at 11.8 mA, where the ECAP is 147 µV and
19% of fibers are recruited, so a target can be held. The thresholds are set
10% either side of that ECAP.

| | Fixed current | Threshold rule | Threshold rule, may exceed programmed | Target holding (proportional step) |
|---|---|---|---|---|
| Pulses within ±20% of target | 66.1% | 90.9% | 91.1% | **99.4%** |
| Pulses above 150% of target | 26.5% | 0.0% | 0.0% | 0.0% |
| RMS ECAP error | 95% | 13.3% | 13.0% | **5.4%** |
| ECAP range | 91–468 µV | 10–207 µV | 10–207 µV | 85–204 µV |

![Posture, current and ECAP when programmed above perception](results/inceptiv/above_perception.png)

- **Both closed loops remove the overstimulation.** That is the stated purpose
  of the threshold rule and it achieves it.
- **Holding a target is tighter.** The threshold rule leaves the ECAP anywhere
  inside its band, and its slow recovery undershoots after each fast cut: the
  ECAP falls to 10 µV for about a second after the cough.
- **Here the step sizes matter.** In-window pulses range from 60% (20% down,
  0.25% up) to 95% (2% down, 5% up) across the same 25 combinations. Fast down
  and slow up, as the device is described, protects against overstimulation at
  the cost of holding the ECAP less steadily.
- **Letting the current exceed the programmed setting changes little** in this
  scenario, where the cord mostly moves closer.

### How this compares with the published results

In a published study of the Inceptiv, the ECAP's coefficient of variation
during prescribed movements was 128% with the loop off and 61% with it on (40
subjects), and 25 of 28 subjects rated overstimulation lower with the loop on. In this simulation the loop cuts the
ECAP's standard deviation by 93% below perception and 85% above it. The
simulated loop does better than the real one, as expected: every ECAP here is
measurable, the only disturbance is posture, and the noise is simple.

The simulator for this electrode configuration (`data/plant_inceptiv.npz`) was
checked against full `nerve_3D.py` runs at six operating points: the number of
fibers firing agrees within two of about 150, and the ECAP within 1.2%. Those
points are well above threshold; the below-perception scenario runs closer to
threshold, where a sample of 300 fibers is coarse.

Sources: [Closed-loop SCS and sensing: now and in the future](https://academic.oup.com/painmedicine/article/27/Supplement_1/S35/8704427)
(Pain Medicine 2026); [Early outcomes with a flexible ECAP based closed loop](https://academic.oup.com/painmedicine/article/26/11/773/8133952)
(Pain Medicine 2025); [Vallejo et al.](https://www.dovepress.com/a-new-direction-for-closed-loop-spinal-cord-stimulation-combining-cont-peer-reviewed-fulltext-article-JPR)
(J Pain Res 2021); [Pilitsis et al.](https://www.frontiersin.org/articles/10.3389/fnins.2021.673998/full)
(Front Neurosci 2021).

## Reproduce

```bash
python -m control.simulate                 # scenario, gain sweep and figures: about 2 minutes
python -m control.simulate --model fem     # the same on the finite-element simulator
python -m control.simulate --model calibrated   # on the calibrated simulator, with 200 posterior draws: about 15 minutes
python -m control.calibrated               # rebuild the calibrated simulator from the calibration's cached thresholds
python -m control.plant                    # rebuild the simulator: about 10 minutes, needs NEURON
python -m control.plant_fem                # rebuild the finite-element simulator: about 5 minutes
python -m control.plant_fem --reference    # full-model runs it is checked against: about 10 minutes
python -m control.inceptiv                 # the Inceptiv-style experiment: about 2 minutes
python -m control.inceptiv --build         # its simulator (guarded cathode, bipolar recording): about 5 minutes
python -m control.inceptiv --reference     # full-model runs that simulator is checked against: about 10 minutes
pytest tests/test_control.py
```

The built simulator is committed, so the first command needs neither NEURON nor
PyTorch.

## Limitations

- **Simulation only, on a synthetic scenario.** The baseline and lying-down
  distances are the README's two postures; the timing and the smaller movements
  are invented.
- **Not the Evoke's algorithm.** These are textbook integral controllers, not a
  reproduction of any device's control law.
- **Not the Inceptiv's algorithm either.** Its structure and programming
  ratios are from publications; its thresholds' exact placement and its step
  sizes are assumptions, and its biphasic pulse, multiple programs and artifact
  handling are not modelled.
- **Two definitions of perception.** The earlier experiments take perception
  as the current that recruits 10% of fibers, after the published model; the
  Inceptiv experiment takes it as the ECAP threshold, after Medtronic's
  publications. In this model the first is 1.44 times the second.
- **The simulators inherit the model's limits:** an analytic field in a
  homogeneous medium or a schematic finite-element anatomy, and for the
  first two a single fiber model and monophasic pulses. Each was checked
  against the full model at two to six operating points only.
- **The calibrated simulator stands for a median patient** and is fitted
  only up to the discomfort level. Its ECAPs above that, which is where
  fixed current takes it, are extrapolated. The Inceptiv-style experiment
  below has not been moved to it and still uses its own earlier simulator.
- **Idealized measurement.** Gaussian noise (5 µV on ECAPs of 100 µV and
  more in the first two models, 2 µV on ECAPs of 10 µV in the calibrated
  one), no stimulus artifact, no dropped or corrupted measurements, and the
  ECAP is available one pulse later. On the calibrated model the result
  depends on the noise level, which was not taken from a device.
- **The ±20% window and the 150% overstimulation level are modelling choices,**
  not clinical thresholds.
- **A staircase plant.** With 300 simulated fibers the ECAP changes in small
  jumps as individual fibers are recruited, which adds jitter a real nerve
  would not have.
