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
   surrogate and the patients' biphasic pulse, both fiber models fit the
   posture data, and both say the cord moves about 2 mm. Neither predicts
   the pulse-width response it was not fitted to: the MRG fiber's chronaxie
   is 552 µs and the Sweeney fiber's 23 µs, against 258 µs in patients.
6. **[Histology](#the-fiber-count-and-what-histology-adds)** bounds the
   fiber count, which the recordings cannot, and with it the posture data
   favour the MRG fiber 13 to 1.
7. **[Without fitting](#the-growth-rate-rise-without-fitting)**, the
   growth-rate rise stays above the published model's. The pulse shape and
   the measured diameter mix were tested and neither explains it.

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
recording), the patients' biphasic pulse and the wide fiber population.

| Unknown | Range allowed |
|---|---|
| CSF thickness, seated | 1.5 to 5.0 mm |
| CSF thickness, lying down | 1.5 to 5.0 mm, thinner than seated |
| Fibers of 6 to 15.9 µm in the dorsal half of the cord | 3,000 to 1,000,000 |
| How fast fiber numbers fall with diameter | from equal numbers to a 63% drop per µm |
| Pulse width of the recordings | 100 to 200 µs, the range the study used |

Four published numbers from the twelve patients measured in both postures
are fitted: the median ECAP threshold and growth rate when seated, and the
change in each on lying down. Two are held back to test the result: the
chronaxie and rheobase of the ECAP threshold, from the patients' pulse-width
sweeps.

**Every combination on a grid is scored: 1.4 million of them, for each
fiber model.** That needs 1.6 million fiber thresholds (1,410 fibers and 90,240
finer ones, described below, at 16 CSF thicknesses and six pulse widths). In
NEURON that is 18 days of processor time for the Sweeney fiber and 64 days
for MRG. The surrogate does it in 11 to 16 minutes, and nothing else in the
loop runs NEURON: a change of diameter distribution is a reweighting, and
the ECAP is assembled from stored single-fiber waveforms.

### The pulse

The patients' pulse has two phases: cathodic, a 30 µs gap, then anodic. The
surrogates were trained on the cathodic phase alone, so the effect of the
second phase was measured with the full fiber models
(`python -m validation.pulse_shape`) and applied as a factor on every
threshold, by fiber diameter and pulse width.

| | Sweeney fiber | MRG fiber |
|---|---|---|
| Threshold with the second phase, at 90 µs | unchanged (within 0.3%) | 18% higher (15% to 24% from 15 to 7 µm) |
| The same at 300 µs | unchanged | 6% higher |
| Single-fiber chronaxie, cathodic phase alone | 26 µs | 456 µs |
| Single-fiber chronaxie, both phases | 26 µs | 759 µs |
| Change in that factor between 2.0 and 4.4 mm of CSF | | 1% (0.5% to 1.3%) |

- **The second phase undoes part of a short pulse's work on the MRG fiber,**
  and less of a long pulse's. That lengthens its chronaxie by two thirds.
- **It does nothing to the Sweeney fiber,** whose membrane has settled long
  before the second phase starts.
- **It does not change the posture effect:** the factor is the same within
  about 1% at the thinnest and thickest CSF.

### Fit and predictions

![Model over patients for the four fitted numbers and the two predicted ones, for both fiber models](results/calibration.png)

| | Patients | Sweeney fiber | MRG fiber |
|---|---|---|---|
| **Fitted** | | | |
| ECAP threshold, seated | 4.5 mA | 4.5 mA (3.4 to 6.6) | 3.5 mA (2.6 to 4.8) |
| Growth rate, seated | 18.4 µV/mA | 8.6 µV/mA (5.6 to 15.9) | 9.1 µV/mA (6.1 to 12.9) |
| Threshold change on lying down | 65.7% lower | 60.1% lower (54.1 to 65.0) | 64.2% lower (58.1 to 68.8) |
| Growth-rate change on lying down | 178.5% higher | 183% higher (165 to 202) | 180% higher (162 to 199) |
| **Predicted, not fitted** | | | |
| Chronaxie | 258 µs (32 to 1295) | 23 µs (22 to 24) | 552 µs (512 to 599) |
| Rheobase | 1.6 mA (0.1 to 8.1) | 4.0 mA (3.0 to 5.8) | 0.8 mA (0.6 to 1.0) |

Model values are posterior medians with 90% intervals; patient ranges are
across all the patients of the study.

- **The posture data alone barely tell the fiber models apart.** Both fit
  all four numbers (best fits: 1.8 standard errors at worst for Sweeney, 1.2
  for MRG), and the evidence favours MRG by a factor of 2.
- **Neither predicts the pulse-width response, and MRG is much closer.** Its
  chronaxie is twice the patients' median and inside their range; the
  Sweeney fiber's is eleven times too short and outside it. In standard
  errors of the patients' median: 2.9 and 2.2 for MRG (chronaxie, rheobase),
  9.2 and 2.9 for Sweeney.
- **The MRG result reproduces the published model's.** That model, also
  MRG-based with a biphasic pulse, reports 669 µs and 0.6 mA. Neither was a
  target here.
- **The pulse shape decides this test.** With the cathodic phase alone the
  MRG prediction was 363 µs, which looked like agreement (1.3 standard
  errors). It was the wrong pulse.
- **Both fits sit low on the seated growth rate,** about half the patients'
  median.

### The fiber count, and what histology adds

![Best fit at each fiber count and diameter mix, with the range histology allows](results/calibration_population.png)

The recordings do not bound the fiber count: its 90% interval runs from
22,000 to 790,000 with the MRG fiber. The figure shows why. Good fits lie
along a ridge on which a steeper fall of fiber numbers with diameter is
offset by a larger total. At discomfort only the largest, closest fibers
are firing (about 2,000 of them), so the recordings fix how many of *those*
there are, and say nothing about the small fibers that make up most of the
count.

Histology supplies what the recordings cannot. The one morphometric study of
the human dorsal columns (Feirabend et al., *Brain* 2002) has been read two
ways by modelling papers. Both are in
[data/dorsal_column_histology.json](data/dorsal_column_histology.json); the
primary paper is paywalled and was not read.

| Reading | Fall in fiber number | Fibers of 6 to 15.9 µm in the modelled 15 mm² |
|---|---|---|
| Zander et al. 2020 (the published model's lineage) | 54% per µm | 249,000 |
| Lee et al. 2011 | 60% per µm | 80,000 |

Restricting the calibration to the range these span:

| With the population from histology | Sweeney fiber | MRG fiber |
|---|---|---|
| Worst of the four fitted numbers, best fit | 2.1 standard errors | 1.6 |
| Evidence relative to the other fiber | 1 | 13 |
| Thinning on lying down | 1.7 mm (1.6 to 1.9) | 2.0 mm (1.7 to 2.4) |
| Fibers of 6 to 15.9 µm | 248,000 (156,000 to 279,000) | 197,000 (87,000 to 279,000) |
| Chronaxie, predicted | 24 µs | 563 µs (522 to 608) |
| Rheobase, predicted | 4.2 mA | 0.8 mA (0.6 to 1.1) |

- **The fiber count is bounded by anatomy, not by the recordings.** Inside
  the histology range the recordings prefer the upper half.
- **Histology is consistent with the fit.** The MRG model still fits all
  four numbers, and the range lies on the ridge.
- **With the population fixed, the posture data favour MRG 13 to 1.** The
  Sweeney fiber needs fewer or more uniform fibers than the histology shows.
- **Nothing else moves:** the thinning and the pulse-width predictions are
  the same with or without it.

### The unknowns

![Posterior of each unknown for both fiber models](results/calibration_parameters.png)

| Unknown, without the histology | Sweeney fiber | MRG fiber |
|---|---|---|
| CSF thickness, seated | 3.5 mm (3.0 to 4.5) | 4.4 mm (3.5 to 5.0, the upper limit) |
| CSF thickness, lying down | 1.8 mm (1.5 to 2.7) | 2.2 mm (1.6 to 2.7) |
| Thinning on lying down | 1.7 mm (1.4 to 1.9) | 2.2 mm (1.8 to 2.5) |
| Fibers of 6 to 15.9 µm | not bounded (19,000 to 890,000) | not bounded (22,000 to 790,000) |
| Fall in fiber number per µm | 39% (10 to 59%) | 50% (18 to 63%) |
| Pulse width | not determined | not determined |
| Fibers firing at discomfort, seated | 550 (360 to 1,000) | 1,800 (950 to 2,500) |

- **What the data pin down: how far the cord moves.** The CSF thins by about
  2 mm on lying down, 1.7 or 2.2 mm depending on the fiber model, with a
  90% interval under 1 mm wide in either. The pulse shape and the histology
  leave it where it was.
- **A discomfort-level ECAP is a small fraction of the fibers:** about 1% of
  them with the MRG fiber.
- **The electrodes matter here too.** With one cathode in place of the
  guarded cathode, the Sweeney fit puts the thinning at 1.9 mm (1.5 to 2.3)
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

Each curve has 600 points, crowded toward the first fiber's threshold. With
many fibers the ECAP reaches 19.4 µV within a few percent of that threshold;
an earlier version with 240 evenly spread points left only a handful of
points there, which made the fit jagged at high fiber counts.

### What the calibration does not do

- **Four numbers, five unknowns.** The fit is not a test; any flexible model
  would pass it. The tests are the held-out pulse-width response, the
  comparison between the two fiber models, and whether the fit survives the
  histology.
- **Medians of a varied group.** The patients' thresholds span 0.6 to
  20.7 mA. The calibration describes a typical patient, not any one of them,
  and the uncertainty on each median is an estimate
  (`validation/calibrate.py`, `targets`), as is the standard error used to
  score the predictions.
- **Thicknesses are limited to the solved range,** 1.5 to 5.0 mm. Both
  fiber models run into one end of it (Sweeney at the thin end lying down,
  MRG at the thick end seated), so those intervals are cut off.
- **The second phase of the pulse is a factor, not a simulation.** One
  factor per diameter and pulse width, measured at one CSF thickness on 60
  fibers, stands for every site and posture. At 150 µs, across 235 fibers
  and two postures, a fiber's own factor is within 0.5% of its diameter's
  (median; 2.4% at worst).
- **The histology is second-hand:** two modelling papers' readings of one
  study of two subjects, measured in the outer 0.3 mm of the dorsal columns
  and applied to the whole dorsal half, as the published models do.
- **Everything else is held fixed:** the anatomy, the conductivities, the
  diameter range.
- **The simulator is checked against NEURON only above 10% recruitment.**
  The calibration works below that, where it relies on the surrogate's
  thresholds for the finer fibers and on their borrowed waveforms.

## The growth-rate rise, without fitting

With nothing fitted and the published model's three CSF thicknesses, the
rise in growth rate from 4.4 to 2.0 mm was 272% for the MRG fiber with equal
numbers of fibers at every diameter, against 232% in the published model.
Two candidate explanations were tested. Neither closes the gap.

| Fluid layer thinning from 4.4 to 2.0 mm, MRG fiber, guarded cathode | ECAP threshold | Growth rate |
|---|---|---|
| Equal numbers at every diameter | 67% lower | 272% higher |
| Numbers halving every 2 µm | 70% lower | 223% higher |
| Numbers as histology has them (54% to 60% fewer per µm) | 63% to 64% lower | 367% to 402% higher (90% intervals: 293% to 646%) |
| Published model | 72% lower | 232% higher |
| Biphasic in place of cathodic-only pulse | 0.5 points more | about 1% more |

- **The pulse shape is not the cause.** The second phase raises thresholds
  by nearly the same factor in both postures.
- **The measured diameter mix makes it worse, not better.** The rise is
  smallest for a moderate fall in fiber numbers and grows again when small
  fibers dominate, as they do in the histology.
- **With that mix the model does match the published model's sizes:**
  thresholds of 2.0 to 2.4 mA at 2.0 mm and 5.4 to 6.7 mA at 4.4 mm
  (published: a 4 µV ECAP at 2.1 and 6.9 mA).
- **What is left is something this model does not share with the published
  one.** The article does not say how the model's ECAP threshold and growth
  rate were read from its curve, and the earlier papers it builds on use a
  sensory variant of MRG.
- **The comparison that matters is with the patients, and there the model
  fits:** the calibration reproduces their 179% with 2.0 to 2.2 mm of
  thinning. The 4.4 and 2.0 mm of the unfitted comparison are the published
  model's assumption, 2.4 mm apart.

## What this does and does not show

- It is a comparison of **summary statistics from one paper**, not of raw
  recordings. The paper's data are not public.
- The fit here is a plain hinge. The paper fits a curved transition with a
  stimulus-artifact term, and its percentages come from a mixed-effects model
  across pulse widths of 100–200 µs.
- **Pulses are monophasic up to the calibration,** which adds the second
  phase of the patients' biphasic pulse as a measured factor. The first two
  stages use one cathode; the guarded cathode comes in with the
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

- **The pulse-width response.** With the patients' pulse the MRG fiber is
  about twice too slow (552 against 258 µs), as the published model is
  (669 µs). A sensory fiber model, or simulating the second phase instead
  of applying a factor, are the next things to try.
- **The growth-rate rise without fitting** is above the published model's
  for every fiber population tried, and furthest above for the one histology
  supports.
- **Absolute values when seated** sit low: the fitted growth rate is about
  half the patients' median, and the MRG fit wants the thickest CSF the
  solved fields allow.
- **The histology was not read at its source.** The fiber count rests on two
  modelling papers' readings of it, which differ threefold.
- **One study.** Every patient number here is from Brucker-Hahn et al.
  (2023).

## Reproduce

```bash
python -m validation.compare_posture                       # under a minute; needs only numpy, scipy and matplotlib
python -m validation.compare_posture --strength-duration   # also re-runs the NEURON thresholds, about 8 minutes
python -m validation.population                            # the four populations, one cathode: about a minute
python -m validation.population --configuration clinical [--model mrg]
python -m validation.calibrate --model mrg --reuse         # the calibration from stored features: seconds
python -m validation.calibrate --model mrg                 # from scratch: half an hour, needs fem/data/fields_dense.npz
python -m validation.pulse_shape [--part pulse_width] [--model sweeney]   # the second phase, in NEURON: ten minutes
```

Rebuilding a simulator for the wide population needs NEURON: add `--build`,
`--check` or `--reference` to `validation.population` (10 minutes for the
Sweeney fiber, about 45 for MRG, and as long again for `--reference`).

The published numbers are in `data/brucker_hahn_2023.json`, transcribed from
the article text.
