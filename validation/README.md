# Comparison with published human recordings

How the model's response to a posture change compares with ECAPs recorded in
patients. The reference is Brucker-Hahn et al., *J Neural Eng* 2023
([doi:10.1088/1741-2552/aceca4](https://doi.org/10.1088/1741-2552/aceca4)), an
open-access study of ECAP growth curves in spinal cord stimulation patients,
seated and supine, with its own computational model.

The model was compared in stages, each changing one thing:

1. **A point source in a uniform medium** gets the drop in threshold with
   posture right, overstates how much steeper the ECAP grows when the cord
   is close, and responds to pulse width ten times too fast.
2. **The layered finite-element field** of [fem/](../fem/README.md) fixes
   neither. It brings absolute growth rates into the patients' range.
3. **[A realistic fiber population](#the-fiber-population)** removes much of
   the growth-rate excess: from 437% to 212% with one cathode, from 526% to
   357% with the guarded cathode the patients had.
4. **[The MRG fiber](../mrg/README.md)** takes that to 272%, against 232% in
   the published model and 179% in patients.
5. **[Calibrated to the patients](#calibration-to-the-patients)** with the
   surrogate, both fiber models fit the posture data. Only the MRG fiber
   predicts the pulse-width response it was not fitted to: a chronaxie of
   363 µs against 258 µs in patients, where the Sweeney fiber gives 23 µs.

![Rise in growth rate against drop in threshold for both versions of this model, the published model and patients](results/posture_comparison.png)

## What was compared

The paper summarizes each growth curve (ECAP amplitude against current) with
two numbers:

- **ECAP threshold:** the current at which an ECAP first appears.
- **Growth rate:** the slope of the curve above that threshold, in µV per mA.

Here both come from a least-squares fit of a hinge (zero below the threshold, a
straight line above it) to the fast simulator's growth curve. The curve is
swept as in the paper's model: up to 1.4 times the current that recruits 10% of
the fibers. The model's far and near postures (lead 5.0 and 3.5 mm from the
fibers) stand in for seated and supine.

## Results: uniform medium

| Near posture relative to far | This model | Patients (12, mixed-model estimate) | Published model (CSF 4.4 to 2.0 mm) |
|---|---|---|---|
| ECAP threshold | 64.7% lower | 65.7% lower (95% CI 59.1–73.0) | 71.9% lower |
| Growth rate | 290% higher | 178.5% higher (95% CI 157.1–202.7) | 231.5% higher |

- **Threshold drop: agrees.** 64.7% against 65.7%. This is the one quantity the
  choice of distances controls, and the two distances were fixed before this
  comparison was made, but one matching number is weak evidence.
- **Growth rate: overstated by about 1.4 times.** The model's growth rate
  rises 3.9-fold; the patients' rises 2.8-fold.
- **Why.** If a posture change did nothing but rescale the current each fiber
  needs, a 64.7% lower threshold would come with a 183% higher growth rate (the
  dashed line in the figure). The patients sit on that line. This model sits
  above it because each fiber's recorded signal is also larger when the cord
  is close. An earlier version of this page blamed the uniform medium for
  that. The finite-element model below shows the layers are not the cause.

The paper's medians for the same 12 patients give a smaller change (threshold
4.5 to 2.0 mA, 56% lower; growth rate 18.4 to 32.0 µV/mA, 74% higher). The
paper does not reconcile the two, so both are reported here.

### Consequences for the closed-loop result

The closed-loop write-up reports that holding the ECAP constant recruits far
fewer fibers when the cord is close. The direction agrees with the paper, the
size does not:

| At equal ECAP, with 29% of fibers recruited in the far posture | This model | Published model |
|---|---|---|
| Fibers recruited in the near posture | 5.0% | 14.7% |
| Far-to-near ratio | 5.8 | 1.9 |

The model exaggerates this effect about three-fold, for the same reason as the
growth rate.

### Absolute values

| | This model, far / near | Patients, seated / supine (medians) |
|---|---|---|
| ECAP threshold | 2.7 / 0.9 mA | 4.5 / 2.0 mA |
| Growth rate | 80 / 311 µV/mA | 18.4 / 32.0 µV/mA |

Thresholds are about half the patients'. Growth rates are 4 to 10 times too
high; across all 284 clinical recordings they range from 0.8 to 171.7 µV/mA, so
only the far-posture value falls inside. The model's ECAPs are correspondingly
large: 172 µV at the top of the far-posture sweep, against a
median of 19 µV at the patients' discomfort threshold.

### Pulse width

| | This model | Patients (median of 16) | Published model |
|---|---|---|---|
| Chronaxie | 24 µs | 258 µs (range 32–1,295) | 669 µs |

The model's fibers respond far too quickly. Lengthening the pulse from 90 to
300 µs lowers the model's threshold by 16%; a chronaxie of 258 µs implies about
52%. Any conclusion about pulse width from this model would be wrong. The
Sweeney membrane has a time constant of about 20 µs, so this is a property of
the fiber model, not of the field.

## Results: finite-element model

Posture here is the thickness of the CSF between the dura and the cord, at the
three values the published model uses, so the two models can be compared pair
by pair. Which thicknesses correspond to seated and supine in the patients is
not known.

| CSF thickness | ECAP threshold: this model | published model | Growth rate: this model | published model |
|---|---|---|---|---|
| 3.2 to 2.0 mm | 47.3% lower | 50.0% lower | 158% higher | 92.5% higher |
| 4.4 to 3.2 mm | 39.5% lower | 43.9% lower | 107% higher | 72.4% higher |
| 4.4 to 2.0 mm | 68.1% lower | 71.9% lower | 433% higher | 232% higher |

For reference, the patients' seated-to-supine change is 65.7% lower and 178.5%
higher.

- **Threshold drop: within 5 percentage points of the published model** for
  all three pairs, with nothing fitted: the geometry and the three thicknesses
  were fixed before the comparison.
- **Growth rate: still overstated,** by 1.5 to 1.9 times relative to the
  published model, and more than in the uniform medium for a similar
  threshold drop.
- **What was tested.** The layered tissue is now in the model, for both
  stimulation and recording, and the excess remains, so the uniform medium was
  not the cause. A single fiber's recorded signal is 1.7 times larger at
  2.0 mm of CSF than at 3.2 mm, and 2.7 times larger than at 4.4 mm; the
  published model's fiber counts imply about 1.9 for the latter. Recording
  between two contacts instead of three, or stretching the action potential
  four-fold in space as a slower membrane would, each changes those factors by
  under 10%. Both together bring the 2.7 down to 2.2
  (`python -m validation.recording_gain`). So this fiber model's brief action
  potential and the recording configuration explain part of the excess, not
  all of it.
- **What is left.** Per recruited fiber, this model's signal matches the
  published model's at 4.4 mm of CSF (8.3 against 8.8 nV with about 29% of
  fibers recruited) and is 40% larger at 2.0 mm (24 against 17 nV with about
  15% recruited). The published model spreads its fibers over the whole dorsal
  half of the cord; this one uses a block 2 mm wide and 1.8 mm deep. A wider
  population would recruit proportionally fewer extra fibers when the cord is
  close, which lowers the growth rate there. That was the leading explanation
  for the rest. It is tested [below](#the-fiber-population).

### Absolute values

| | This model, CSF 4.4 / 3.2 / 2.0 mm | Patients, seated / supine (medians) |
|---|---|---|
| ECAP threshold | 12.6 / 7.6 / 4.0 mA | 4.5 / 2.0 mA |
| Growth rate | 7.0 / 14.6 / 37.5 µV/mA | 18.4 / 32.0 µV/mA |

- **Growth rates are now inside the patients' range** (0.8 to 171.7 µV/mA) at
  every thickness and bracket the two medians. In the uniform medium they were
  4 to 10 times too high.
- **Thresholds are now 2 to 3 times the patients',** where the uniform medium
  gave about half. With 2.0 or 3.2 mm of CSF the layered field drives the
  fibers 0.4 times as hard as a point source at the same distance, and this
  fiber model is probably less excitable than the one the published model
  uses. The pulse also differs: one contact against a distant
  return here, a guarded cathode in the patients.
- **ECAPs are still large:** 78 to 152 µV at the top of the sweep, against a
  patient median of 19 µV at the discomfort threshold. Most of that is how many
  fibers the simulated sample stands for: 30,000 here, 10,000 in the published
  model.

### Recruitment at equal ECAP

| At equal ECAP, CSF 4.4 against 2.0 mm | This model | Published model |
|---|---|---|
| 29% of fibers recruited at 4.4 mm | 7.7% at 2.0 mm, ratio 3.8 | 14.7%, ratio 1.9 |
| 3% of fibers recruited at 4.4 mm | 1.3% at 2.0 mm, ratio 2.3 | ratio 1.8 |

Better than the uniform medium's ratio of 5.8, still about twice the published
model's, for the same reason as the growth rate.

### Pulse width

The chronaxie is 25 µs, against 24 µs in the uniform medium and 258 µs in
patients. The field does not change it, as expected for a property of the
fiber's membrane.

## The fiber population

The finite-element model overstated the growth-rate rise, and the leading
explanation was its fiber population: 300 fibers of 9 ± 1 µm in a block of
the dorsal columns 2 mm wide and 1.8 mm deep, where the published model
spreads fibers of 6 to 15.9 µm over the dorsal half of the cord. That is now
tested. It is a large part of the answer, and not all of it.

![Growth-rate rise for four fiber populations against the published model and patients](results/population.png)

Same electrodes as the sections above (one cathode, tripolar recording):

| Fibers (CSF thinning from 4.4 to 2.0 mm) | ECAP threshold | Growth rate (90% interval) |
|---|---|---|
| Small block, 9 ± 1 µm (the model so far) | 68.5% lower | 437% higher (335 to 535) |
| Dorsal half of the cord, 9 ± 1 µm | 68.9% lower | 320% higher (284 to 376) |
| Small block, 6 to 15.9 µm | 69.0% lower | 266% higher (224 to 336) |
| Dorsal half of the cord, 6 to 15.9 µm | 68.7% lower | 212% higher (179 to 248) |
| Published model | 71.9% lower | 232% higher |
| Patients, seated to supine | 65.7% lower | 178.5% higher (157 to 203) |

- **Both differences matter, about equally.** Spreading the fibers out or
  widening the range of diameters each removes roughly half of the excess.
  The threshold drop does not move.
- **Why: two separate effects.** If a thinner CSF layer did nothing but
  rescale the current every fiber needs, a 68.7% drop in threshold would
  raise the growth rate by 220%. The narrow block gave twice that, because a
  recruited fiber's recorded signal was also 2.5 times larger with the cord
  close.
  - *A range of diameters* changes which fibers are recruited. With the cord
    far away the field is diffuse and the largest fibers fire first, wherever
    they are; with the cord close, position matters more and smaller fibers
    near the lead join in. Large fibers give large signals, so the average
    recruited fiber's signal now gains 1.7 times from a closer cord, not 2.5.
  - *A wide region* spreads recruitment over a wider range of current when
    the cord is close: going from 2% to 20% of the fibers takes 2.1 times the
    current at 2.0 mm against 1.8 times at 4.4 mm. In the block those were
    1.6 and 1.5.
- **One assumption carries weight.** The table gives every diameter from 6 to
  15.9 µm equal numbers. The published model weights diameters by measured
  densities, which could not be retrieved. If numbers halve every 8 µm of
  diameter the rise is 187%, every 4 µm 154%, and steeper than that this
  readout is no longer stable. The [calibration](#calibration-to-the-patients)
  below treats that steepness as an unknown.

### With the published model's electrodes

The published model and the patients' stimulators use a guarded cathode (a
cathode between two anodes) and record between two contacts. Every
comparison above uses one cathode against a distant return. Repeating the
test with the clinical electrodes changes the answer:

![Narrow against wide population for each fiber model and electrode configuration](results/population_variants.png)

| Wide population, CSF 4.4 to 2.0 mm | ECAP threshold | Growth rate (90% interval) |
|---|---|---|
| Sweeney fiber, one cathode | 68.7% lower | 212% higher (179 to 248) |
| Sweeney fiber, guarded cathode | 70.4% lower | 357% higher (338 to 380) |
| MRG fiber, guarded cathode | 67.1% lower | 272% higher (255 to 303) |
| Published model (guarded cathode) | 71.9% lower | 232% higher |

- **The agreement with one cathode was partly luck.** With the guarded
  cathode the wide population still lowers the rise, from 526% to 357%, but
  it stays 1.5 times the published model's.
- **It is the stimulating electrodes, not the recording.** Swapping only the
  recording between tripolar and bipolar moves the rise by under 15 points;
  swapping only the stimulation moves it by about 150.
- **Thresholds agree closely in this configuration.** The drop is within 2
  points of the published model for all three pairs of thicknesses (70.4%
  against 71.9%, 48.3% against 50.0%, 42.8% against 43.9%), and the absolute
  thresholds are 6.7 and 2.0 mA at 4.4 and 2.0 mm, where the published model
  reaches a 4 µV ECAP at 6.9 and 2.1 mA.
- **The fiber model accounts for much of the rest.** With the MRG fiber in
  place of the Sweeney fiber and nothing else changed, the rise falls from
  357% to 272%. For the other two pairs of thicknesses it is 105% and 82%,
  against 92.5% and 72.4% in the published model.
- **What remains.** The rise is still 1.2 times the published model's and
  1.5 times the patients'. It depends on the unknown mix of diameters: if
  fiber numbers halve every 4 µm it is 246%, every 2 µm 223%. The MRG
  fiber's threshold drop is 67.1%, 5 points short of the published model.
- **Recruitment at equal ECAP is still off at small ECAPs.** For the same
  ECAP, the far posture needs 1.8 times the fibers of the near one when
  about a quarter of the fibers are firing (published model 1.9), and 3.9
  times when a few percent are (published 1.8). With the Sweeney fiber
  those are 2.5 and 2.7.

### How one simulation gives every population

Only one population is simulated: 1,410 fibers, 30 per site at 47 sites
across the dorsal half of the cord, one in every 0.33 µm band of diameter
from 6 to 15.9 µm. Any narrower population is the same fibers counted
differently (`EcapPlant.with_weights`): a weight of zero outside the block,
or weights following a bell curve around 9 µm. Intervals in the table are
from resampling the 1,410 fibers 200 times.

Three checks:

- **Surrogate, on sites and diameters it was not trained on:** against NEURON
  for 600 of the new fibers, median error 0.10%, largest 0.84%, the same at
  the new lateral sites as in the original block.
- **Fast simulator against the full model** (every fiber in NEURON) at two
  operating points: ECAP within 0.5%, the same number of fibers firing (291
  of 291 and 345 of 345).
- **Reweighting:** the block population picked out of the 1,410 gives 68.5%
  and 437%; the 300-fiber simulator built for that population gave 68.1% and
  433%.

The same checks for the clinical electrodes:

| | Surrogate against NEURON, 600 fibers | Fast simulator against the full model |
|---|---|---|
| Sweeney fiber | median 0.37%, largest 0.65% | ECAP within 0.2%; 270 of 273 and 292 of 295 fibers |
| MRG fiber | median 0.83%, largest 6.0% | ECAP within 1.3%; 295 of 294 and 316 of 319 fibers |

## Calibration to the patients

The comparisons above fix the model's unknowns by hand: three CSF
thicknesses borrowed from the published model, equal numbers of fibers at
every diameter, 30,000 fibers, a 100 µs pulse. None of those is known for the
patients. The calibration asks instead which values are consistent with what
was measured, using the clinical electrodes (guarded cathode, bipolar
recording) and the wide fiber population.

| Unknown | Range allowed |
|---|---|
| CSF thickness, seated | 1.5 to 5.0 mm |
| CSF thickness, lying down | 1.5 to 5.0 mm, thinner than seated |
| Fibers of 6 to 15.9 µm in the dorsal half of the cord | 3,000 to 300,000 |
| How fast fiber numbers fall with diameter | from equal numbers to a 63% drop per µm |
| Pulse width of the recordings | 100 to 200 µs, the range the study used |

Four published numbers from the twelve patients measured in both postures
are fitted: the median ECAP threshold and growth rate when seated, and the
change in each on lying down. Two are held back to test the result: the
chronaxie and rheobase of the ECAP threshold, from the patients' pulse-width
sweeps.

**Every combination on a grid is scored: 1.1 million of them, for each
fiber model.** That needs 1.6 million fiber thresholds (1,410 fibers and
90,240 finer ones, described below, at 16 CSF thicknesses and six pulse
widths). In NEURON that is 18 days of processor time for the Sweeney fiber
and 64 days for MRG. The surrogate does it in 11 to 16 minutes, and nothing
else in the loop runs NEURON: a change of diameter distribution is a
reweighting, and the ECAP is assembled from stored single-fiber waveforms.

![Model over patients for the four fitted numbers and the two predicted ones, for both fiber models](results/calibration.png)

| | Patients | Sweeney fiber | MRG fiber |
|---|---|---|---|
| **Fitted** | | | |
| ECAP threshold, seated | 4.5 mA | 4.6 mA (3.4 to 6.8) | 3.3 mA (2.4 to 4.5) |
| Growth rate, seated | 18.4 µV/mA | 14.6 µV/mA (6.1 to 32.0) | 9.2 µV/mA (6.2 to 13.7) |
| Threshold change on lying down | 65.7% lower | 59.3% lower (55.0 to 64.0) | 63.8% lower (58.0 to 67.7) |
| Growth-rate change on lying down | 178.5% higher | 184% higher (166 to 203) | 180% higher (162 to 200) |
| **Predicted, not fitted** | | | |
| Chronaxie | 258 µs (32 to 1295) | 23 µs (21 to 24) | 363 µs (338 to 388) |
| Rheobase | 1.6 mA (0.1 to 8.1) | 4.0 mA (3.0 to 6.0) | 1.0 mA (0.7 to 1.3) |

Model values are posterior medians with 90% intervals; patient ranges are
across all the patients of the study.

- **The posture data cannot tell the fiber models apart.** Both fit all four
  numbers to within about one standard error (best fits: 1.1 for Sweeney,
  1.3 for MRG, at worst), and the evidence for the two differs by a factor
  of 1.2.
- **The pulse-width data can.** The MRG fiber's chronaxie and rheobase are
  1.3 and 1.5 standard errors from the patients' medians. The Sweeney
  fiber's are 9 and 3. Neither was fitted. The published model's own
  chronaxie is 669 µs, further from the patients than this one.
- **The MRG fit is not free of strain.** Its fibers are excitable enough
  that matching the seated threshold takes the thickest CSF the solved
  fields allow, and its seated threshold and growth rate both sit low (3.3
  against 4.5 mA, 9.2 against 18.4 µV/mA).

![Posterior of each unknown for both fiber models](results/calibration_parameters.png)

| Unknown | Sweeney fiber | MRG fiber |
|---|---|---|
| CSF thickness, seated | 3.7 mm (3.1 to 4.7) | 4.4 mm (3.5 to 5.0, the upper limit) |
| CSF thickness, lying down | 2.0 mm (1.5 to 2.8) | 2.2 mm (1.6 to 2.7) |
| Thinning on lying down | 1.7 mm (1.5 to 1.9) | 2.2 mm (1.8 to 2.5) |
| Fibers of 6 to 15.9 µm | 119,000 (19,000 to 300,000) | 119,000 (17,000 to 300,000) |
| Fall in fiber number per µm | 18% (0 to 45%) | 39% (10 to 63%) |
| Pulse width | not determined | not determined |
| Fibers firing at discomfort, seated | 370 (250 to 730) | 1,700 (910 to 2,800) |

- **What the data pin down: how far the cord moves.** The CSF thins by about
  2 mm on lying down, 1.7 or 2.2 mm depending on the fiber model, with a
  90% interval under 1 mm wide in either.
- **What they leave open:** the pulse width, and the fiber count beyond a
  floor of about 17,000. The count trades against how fast fiber numbers
  fall with diameter (correlation 0.5 to 0.7 in the posterior), and its
  upper end is the limit of the allowed range, not a finding.
- **A discomfort-level ECAP is a small fraction of the fibers:** about 1.4%
  of them with the MRG fiber, 0.3% with Sweeney.
- **The electrodes matter here too.** With one cathode in place of the
  guarded cathode, the Sweeney fit puts the thinning at 1.9 mm (1.6 to 2.3)
  instead of 1.7.

### How the growth curve is read

The clinic sweeps the current from zero until the patient reports
discomfort. The calibration does the same: each model curve runs from zero
to the current where the ECAP reaches 19.4 µV, the patients' median at
discomfort, and the threshold and growth rate come from the same hinge fit as
before. Earlier sections sweep to 1.4 times the current that recruits 10% of
the fibers, as the published model does. The two differ: at 19.4 µV well
under 5% of the fibers are firing.

That is a handful of the 1,410 simulated fibers, too few for a smooth curve.
So each simulated fiber is resolved into 64 finer ones that fill its 0.4 mm
cell of the cord and its 0.33 µm band of diameters, 90,240 in all, each with
its own surrogate threshold (`python -m fem.build --dense` solves the fields
at the extra positions). They borrow the simulated fiber's recorded waveform.
The finer fibers are consistent with the ones they refine: their median
threshold is within 3% of their cell's fiber in 90% of cells, and above 10%
recruitment the two populations give the same ECAP to within 1% (checked for
the Sweeney fiber with one cathode).

### What the calibration does not do

- **Four numbers, five unknowns.** The fit is not a test; any flexible model
  would pass it. The tests are the held-out pulse-width response and the
  comparison between the two fiber models.
- **Medians of a varied group.** The patients' thresholds span 0.6 to
  20.7 mA. The calibration describes a typical patient, not any one of them,
  and the uncertainty on each median is an estimate
  (`validation/calibrate.py`, `targets`), as is the standard error used to
  score the predictions.
- **Thicknesses are limited to the solved range,** 1.5 to 5.0 mm. Both
  fiber models run into one end of it (Sweeney at the thin end lying down,
  MRG at the thick end seated), so those intervals are cut off.
- **The pulse is still monophasic.** The patients' pulses were biphasic.
- **Everything else is held fixed:** the anatomy, the conductivities, the
  diameter range.
- **The simulator is checked against NEURON only above 10% recruitment.**
  The calibration works below that, where it relies on the surrogate's
  thresholds for the finer fibers and on their borrowed waveforms.

## What this does and does not show

- It is a comparison of **summary statistics from one paper**, not of raw
  recordings. The paper's data are not public.
- The fit here is a plain hinge. The paper fits a curved transition with a
  stimulus-artifact term, and its percentages come from a mixed-effects model
  across pulse widths of 100–200 µs.
- **Pulses are monophasic throughout;** the patients' were biphasic. The
  first two stages use one cathode; the guarded cathode comes in with the
  fiber-population test.
- Which CSF thicknesses correspond to seated and supine is not known for
  these patients. The paper's own model uses 3.2 mm as its reference and
  varies the thickness between 2.0 and 4.4 mm; the calibration infers them.
- The tissue conductivities in the finite-element model were not checked
  against their sources (see [fem/README.md](../fem/README.md)).
- The MRG fiber was not checked number for number against its original
  implementation (see [mrg/README.md](../mrg/README.md)).
- With 300 simulated fibers the growth curve has steps; widening the sweep to
  twice the 10% current changes the two headline numbers by less than 6
  percentage points (65.4% and 295%). The wide population has 1,410.

## What is still open

- **The growth-rate rise** is 272% in the best version of this model, 232%
  in the published model, 179% in patients. Candidates: the mix of fiber
  diameters (measured densities would settle it), collaterals into the gray
  matter, and the biphasic pulse.
- **Absolute values with the MRG fiber** sit low: threshold and growth rate
  when seated are both under the patients' medians at the thickest CSF
  solved. Fields for thicker CSF, or less conductive tissue between the lead
  and the cord, would be the next things to try.
- **The fiber count** is bounded only from below.
- **One study.** Every number here is from Brucker-Hahn et al. (2023).
- **The closed-loop results** in [control/](../control/README.md) still use
  the small block of Sweeney fibers. They have not been re-run on the
  calibrated model.

## Reproduce

```bash
python -m validation.compare_posture                       # under a minute; needs only numpy, scipy and matplotlib
python -m validation.compare_posture --strength-duration   # also re-runs the NEURON thresholds, about 8 minutes
python -m validation.population                            # the four populations, one cathode: about a minute
python -m validation.population --configuration clinical [--model mrg]
python -m validation.calibrate --model mrg --reuse         # the calibration from stored features: seconds
python -m validation.calibrate --model mrg                 # from scratch: half an hour, needs fem/data/fields_dense.npz
```

Rebuilding a simulator for the wide population needs NEURON: add `--build`,
`--check` or `--reference` to `validation.population` (10 minutes for the
Sweeney fiber, about 45 for MRG, and as long again for `--reference`).

The published numbers are in `data/brucker_hahn_2023.json`, transcribed from
the article text.
