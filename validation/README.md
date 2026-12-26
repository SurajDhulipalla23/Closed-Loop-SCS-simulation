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
   surrogates and the patients' biphasic pulse, three fiber models fit the
   posture data, and the two MRG fibers say the cord moves 2.1 mm. None
   predicts the pulse-width response it was not fitted to: the chronaxie is
   23 µs for the Sweeney fiber, 551 µs for the MRG fiber and 438 µs for its
   sensory variant, against 258 µs in patients.
6. **[Histology](#the-fiber-count-and-what-histology-adds)** bounds the
   fiber count, which the recordings cannot, and with it the posture data
   favour the MRG fibers over the Sweeney fiber 14 and 22 to 1.
7. **[Neural posterior estimation](#the-same-posterior-from-a-neural-estimator)**
   reproduces the grid's posterior once it has 30,000 simulations, with
   intervals that hold what they claim. It saves nothing at five unknowns;
   it shows what one patient's recording can determine.
8. **[Without fitting](#the-growth-rate-rise-without-fitting)**, the
   growth-rate rise stays above the published model's. The pulse shape, the
   measured diameter mix and the sensory fiber were tested and none explains
   it.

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
| MRG fiber, sensory variant | median 0.45%, largest 5.5% (a different sample: 300 cases on 143 fibers kept out of the network's training, [mrg/](../mrg/README.md#the-networks-the-calibration-uses)) | ECAP within 2.7%; 291 of 290 and 307 of 307 fibers |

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

**Every combination on a grid is scored: 1.4 million of them, for each of
three fiber models** (Sweeney, MRG and the
[sensory variant of MRG](../mrg/README.md#the-sensory-variant)). That needs
1.6 million fiber thresholds (1,410 fibers and 90,240 finer ones, described
below, at 16 CSF thicknesses and six pulse widths). In NEURON, with the
biphasic pulse, that is 110 days of processor time for the MRG fiber and 140
for the sensory variant. The surrogates do it in 13 to 26 minutes, and
nothing else in the loop runs NEURON: a change of diameter distribution is a
reweighting, and the ECAP is assembled from stored single-fiber waveforms.

### The pulse

The patients' pulse has two phases: cathodic, a 30 µs gap, then anodic. What
the second phase does to a fiber was measured in NEURON
(`python -m validation.pulse_shape`):

| | Sweeney fiber | MRG fiber |
|---|---|---|
| Threshold with the second phase, at 90 µs | unchanged (within 0.3%) | 18% higher (15% to 24% from 15 to 7 µm) |
| The same at 300 µs | unchanged | 6% higher |
| Single-fiber chronaxie, cathodic phase alone | 26 µs | 456 µs |
| Single-fiber chronaxie, both phases | 26 µs | 759 µs |

- **The second phase undoes part of a short pulse's work on the MRG fiber,**
  and less of a long pulse's. That lengthens its chronaxie by two thirds.
- **It does nothing to the Sweeney fiber,** whose membrane has settled long
  before the second phase starts.

So for the MRG fibers the calibration has to get the second phase right, and
how it is modelled turned out to decide the answer. Three ways were tried
for the MRG fiber, each checked in NEURON on the 40 most excitable fibers of
the population at each of two CSF thicknesses (fibers no network was trained
on; `python -m validation.pulse_shape --part surrogate`):

| Thresholds for the biphasic pulse | Calibrated chronaxie | Error on those fibers' chronaxie |
|---|---|---|
| One-phase network times a factor measured by diameter and pulse width | 552 µs | 44 µs short |
| Network trained on both pulse shapes, never on the guarded cathode | 641 µs | 67 µs long |
| The same with NEURON runs of the calibration's own fibers added (used) | 551 µs | 16 µs short |

- **A network that is within 1% on thresholds was 90 µs off on the
  chronaxie.** The chronaxie is set by the ratio of thresholds at two pulse
  widths, and moves about 50 µs for each 1% of error in that ratio. The
  general network's errors on the guarded cathode were +1.1% at 100 µs and
  −0.2% at 200 µs: small, and tilted.
- **The fix is data, not a correction:** 1,500 NEURON thresholds on the
  population the calibration uses, with every fifth fiber kept out to test
  on ([mrg/](../mrg/README.md#the-networks-the-calibration-uses)). The
  network's error on those unseen fibers is 0.1% at every pulse width.
- **The sensory variant** has a network built the same way: 498 µs against
  511 µs in NEURON on its 40 fibers.
- **The first and third rows agree by luck, in part.** On single fibers the
  factor is 44 µs short; over the population the two give the same 551 µs.

The Sweeney fiber keeps its one-phase network: for that fiber the factor is
1 within 0.3%.

### Fit and predictions

![Model over patients for the four fitted numbers and the two predicted ones, for the three fiber models](results/calibration.png)

| | Patients | Sweeney fiber | MRG fiber | MRG fiber, sensory variant |
|---|---|---|---|---|
| **Fitted** | | | | |
| ECAP threshold, seated | 4.5 mA | 4.5 mA (3.4 to 6.6) | 3.4 mA (2.4 to 4.7) | 3.7 mA (2.7 to 4.9) |
| Growth rate, seated | 18.4 µV/mA | 8.6 µV/mA (5.6 to 15.9) | 9.0 µV/mA (6.0 to 12.8) | 11.8 µV/mA (6.5 to 35.1) |
| Threshold change on lying down | 65.7% lower | 60.1% lower (54.1 to 65.0) | 64.5% lower (58.5 to 69.2) | 63.9% lower (57.3 to 69.8) |
| Growth-rate change on lying down | 178.5% higher | 183% higher (165 to 202) | 179% higher (161 to 199) | 180% higher (162 to 200) |
| Worst of the four at the best fit | | 1.8 standard errors | 1.2 | 0.5 |
| **Predicted, not fitted** | | | | |
| Chronaxie | 258 µs (32 to 1295) | 23 µs (22 to 24) | 551 µs (482 to 624) | 438 µs (407 to 513) |
| Rheobase | 1.6 mA (0.1 to 8.1) | 4.0 mA (3.0 to 5.8) | 0.8 mA (0.6 to 0.9) | 0.9 mA (0.7 to 1.2) |
| Chronaxie, in standard errors of the patients' median | | 9.2 short | 2.9 long | 2.0 long |

Model values are posterior medians with 90% intervals; patient ranges are
across all the patients of the study.

- **All three fiber models fit the posture data,** the sensory variant most
  closely. The evidence favours it over the MRG fiber by a factor of 1.5
  and over the Sweeney fiber by 3.5, which is not much: four numbers cannot
  tell fiber models apart.
- **None predicts the pulse-width response.** The Sweeney fiber is eleven
  times too fast. The MRG fiber is 2.1 times too slow and its sensory
  variant 1.7 times; both are inside the patients' range, which is wide,
  and 2.9 and 2.0 standard errors from their median.
- **The sensory membrane closes about a third of the gap,** and the last
  two thirds are not explained by anything in this model.
- **The MRG result agrees with the published model's.** That model, also
  MRG-based with a biphasic pulse, reports 669 µs and 0.6 mA. Neither was a
  target here.
- **The pulse shape decides this test.** With the cathodic phase alone the
  MRG prediction was 363 µs, which looked like agreement (1.3 standard
  errors). It was the wrong pulse.
- **Every fit sits low on the seated growth rate,** half to two thirds of
  the patients' median.

### The fiber count, and what histology adds

![Best fit at each fiber count and diameter mix, with the range histology allows](results/calibration_population.png)

The recordings do not bound the fiber count: its 90% interval runs from
12,000 to 710,000 with the sensory fiber. The figure shows why. Good fits
lie along a ridge on which a steeper fall of fiber numbers with diameter is
offset by a larger total. At discomfort only the largest, closest fibers
are firing (one or two thousand of them), so the recordings fix how many of
*those* there are, and say nothing about the small fibers that make up most
of the count.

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

| With the population from histology | Sweeney fiber | MRG fiber | MRG fiber, sensory variant |
|---|---|---|---|
| Worst of the four fitted numbers, best fit | 2.1 standard errors | 1.1 | 1.0 |
| Evidence relative to the Sweeney fiber | 1 | 14 | 22 |
| Thinning on lying down | 1.7 mm (1.6 to 1.9) | 2.0 mm (1.7 to 2.4) | 2.0 mm (1.7 to 2.3) |
| Fibers of 6 to 15.9 µm | 248,000 (156,000 to 279,000) | 175,000 (87,000 to 279,000) | 175,000 (98,000 to 279,000) |
| Fibers firing at discomfort, seated | 1,000 (820 to 1,500) | 2,300 (1,800 to 3,000) | 1,700 (1,100 to 2,200) |
| Chronaxie, predicted | 24 µs | 583 µs (520 to 639) | 492 µs (428 to 544) |
| Rheobase, predicted | 4.2 mA | 0.8 mA (0.6 to 1.0) | 1.0 mA (0.7 to 1.3) |
| Chronaxie, in standard errors of the patients' median | 9.1 short | 3.1 long | 2.5 long |

- **The fiber count is bounded by anatomy, not by the recordings.** Inside
  the histology range the recordings prefer the upper half.
- **Histology is consistent with the fit.** Both MRG fibers still fit all
  four numbers, and the range lies on the ridge.
- **With the population fixed, the posture data reject the Sweeney fiber**
  (14 and 22 to 1), which needs fewer or more uniform fibers than the
  histology shows. They do not separate the two MRG fibers (1.6 to 1).
- **The thinning does not move.** The pulse-width predictions move 30 to
  50 µs further from the patients.

**The calibrated simulator** used by the [closed loop](../control/README.md#on-the-calibrated-model)
and the [MCP server](../scs_mcp/README.md) is the sensory fiber at its most
probable parameters with the histology: of the three it fits the posture
data best and is closest on the pulse-width data it was not fitted to.

### The unknowns

![Posterior of each unknown for the three fiber models](results/calibration_parameters.png)

| Unknown, without the histology | Sweeney fiber | MRG fiber | MRG fiber, sensory variant |
|---|---|---|---|
| CSF thickness, seated | 3.5 mm (3.0 to 4.5) | 4.4 mm (3.4 to 5.0, the upper limit) | 4.3 mm (3.5 to 5.0, the upper limit) |
| CSF thickness, lying down | 1.8 mm (1.5 to 2.7) | 2.2 mm (1.6 to 2.7) | 2.2 mm (1.6 to 2.8) |
| Thinning on lying down | 1.7 mm (1.4 to 1.9) | 2.1 mm (1.8 to 2.4) | 2.1 mm (1.8 to 2.4) |
| Fibers of 6 to 15.9 µm | not bounded (19,000 to 890,000) | not bounded (17,000 to 790,000) | not bounded (12,000 to 710,000) |
| Fall in fiber number per µm | 39% (10 to 59%) | 45% (10 to 63%) | 33% (0 to 63%) |
| Pulse width | not determined | not determined | not determined |
| Fibers firing at discomfort, seated | 550 (360 to 1,000) | 1,700 (870 to 2,600) | 570 (230 to 1,800) |

- **What the data pin down: how far the cord moves.** The CSF thins by about
  2 mm on lying down: 2.1 mm with either MRG fiber and 1.7 mm with the
  Sweeney fiber, with a 90% interval under 1 mm wide in each. The pulse
  shape, the membrane type and the histology leave it where it was.
- **A discomfort-level ECAP is a small fraction of the fibers:** about 1% of
  them with either MRG fiber.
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
  comparison between the three fiber models, and whether the fit survives the
  histology.
- **Medians of a varied group.** The patients' thresholds span 0.6 to
  20.7 mA. The calibration describes a typical patient, not any one of them,
  and the uncertainty on each median is an estimate
  (`validation/calibrate.py`, `targets`), as is the standard error used to
  score the predictions.
- **Thicknesses are limited to the solved range,** 1.5 to 5.0 mm. Both
  fiber models run into one end of it (Sweeney at the thin end lying down,
  MRG at the thick end seated), so those intervals are cut off.
- **The thresholds are a network's, not NEURON's.** For the two MRG fibers
  the networks were trained on the calibration's own population and tested
  on fibers kept out of it: median error 0.45%, and the chronaxie of the
  most excitable fibers within 3% of NEURON's. The finer fibers below sit
  between the fibers trained on and were not simulated in NEURON.
- **The sensory fit is the noisiest of the three.** Fewer of its fibers fire
  at discomfort, so its growth curves are read from fewer fibers and the
  fit is patchier along the ridge of the figure above.
- **The sensory fiber is an implementation from the paper,** not checked
  against its authors' code ([mrg/](../mrg/README.md#the-sensory-variant)).
- **The histology is second-hand:** two modelling papers' readings of one
  study of two subjects, measured in the outer 0.3 mm of the dorsal columns
  and applied to the whole dorsal half, as the published models do.
- **Everything else is held fixed:** the anatomy, the conductivities, the
  diameter range.
- **The simulator is checked against NEURON only above 10% recruitment.**
  The calibration works below that, where it relies on the surrogate's
  thresholds for the finer fibers and on their borrowed waveforms.

## The same posterior from a neural estimator

The grid is exact, and possible only because there are five unknowns. Each
further unknown (a conductivity, the lead's position) would multiply it.
`validation/inference.py` asks whether a method that scales past five gives
the same answer here, where the answer is known.

The method is flow matching posterior estimation (Wildberger et al. 2023).
A network is trained on simulated pairs of parameters and observations to
turn noise into the parameters that could have produced an observation. It
is told nothing about the likelihood. The simulator is the calibration's
stored feature table for the sensory fiber, interpolated, with the
uncertainty of the published medians as measurement noise. The reference is
importance sampling on the same simulator: 20 million draws from the prior,
weighted by the likelihood (effective sample size 170,000).

![Posterior from the network over the reference, and coverage on synthetic patients](results/inference_mrg_sensory.png)

| | Grid | Importance sampling | Network |
|---|---|---|---|
| CSF, seated [mm] | 4.3 (3.5 to 5.0) | 4.23 (3.51 to 4.91) | 4.25 (3.51 to 4.91) |
| CSF, lying [mm] | 2.2 (1.6 to 2.8) | 2.16 (1.61 to 2.79) | 2.21 (1.62 to 2.80) |
| Thinning on lying down [mm] | 2.1 (1.8 to 2.4) | 2.05 (1.77 to 2.31) | 2.04 (1.76 to 2.29) |
| Fibers [thousands] | 124 (12 to 706) | 121 (13 to 632) | 125 (16 to 646) |
| Chronaxie, held out [µs] | 438 (407 to 513) | 440 (411 to 504) | 440 (412 to 493) |

Medians and 90% intervals for the published patient medians, the network
trained on 100,000 simulations. The grid's values sit on grid points.

Three checks of the network:

- **Against the reference:** no 5%, 50% or 95% point is off by more than
  4.3% of its interval's width.
- **Not identical:** a classifier tells the network's draws from the
  reference's with 63% accuracy (two reference samples: 50%). The marginals
  agree; the joint shape does not quite.
- **Coverage, which needs no reference:** for 1,000 synthetic patients drawn
  from the prior, the true value is inside the network's x% interval x% of
  the time to within 3.5 percentage points, over six quantities and nine
  levels. Sampling noise alone gives about 3. The largest gap is for the
  cord's movement, whose intervals are slightly too narrow (46.5% at the
  50% level).

### How many simulations it needs

| Simulated patients | Largest shift of an interval end | Worst coverage gap | Classifier accuracy |
|---|---|---|---|
| 1,000 | 86% of its width | 80 points | 1.00 |
| 3,000 | 81% | 72 points | 0.99 |
| 10,000 | 51% | 8 points | 0.82 |
| 30,000 | 8% | 4 points | 0.63 |
| 100,000 | 4% | 3.5 points | 0.63 |

Each network trains in about a minute on a laptop. Below 10,000 the network
is confidently wrong (and varies from run to run: 74% and 86% in two runs
at 1,000). At 10,000 its coverage is
within 8 points while its intervals for the published medians are still
off by half their width, so the coverage check alone is too lenient a
test. It needs 30,000.

**That is no saving here.** A simulated patient is two growth curves, so
30,000 of them are 60,000 curves, against 121,176 for the grid, and
training comes on top. The grid also gives the evidence for comparing fiber
models, which this method does not. With five unknowns the grid is the
better tool, and importance sampling is faster per posterior (0.5 s against
2 s). The estimator earns its place only with more unknowns, where its cost
does not multiply.

### What one patient's recording determines

Once trained, the network returns the posterior for any four numbers in two
seconds, so the question can be put for a thousand synthetic patients
instead of one set of medians:

| | Correlation of the posterior median with the truth | 90% interval, as a share of the prior's |
|---|---|---|
| Thinning on lying down | 0.98 | 18% |
| CSF, lying | 0.84 | 55% |
| CSF, seated | 0.79 | 62% |
| Fibers | 0.69 | 76% |
| Steepness of the diameter distribution | 0.53 | 94% |
| Pulse width | 0.29 | 97% |

A patient's threshold and growth rate in two postures pin down how far the
cord moved, and little else. That is the calibration's conclusion again,
now for individual patients and not only for the medians.

Limits: the simulator is the stored table, so this tests the inference
method and not an end-to-end saving; the synthetic patients come from the
same prior and noise model the network was trained on; and one training
run per budget, so the learning curve has no error bars.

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
| Sensory variant, biphasic pulse, equal numbers at every diameter | 67% lower | 305% higher (286% to 323%) |
| Sensory variant, numbers as histology has them | 62% to 63% lower | 392% to 465% higher |
| Published model | 72% lower | 232% higher |
| Biphasic in place of cathodic-only pulse, MRG fiber | 0.5 points more | about 1% more |

- **The pulse shape is not the cause.** The second phase raises thresholds
  by nearly the same factor in both postures.
- **The measured diameter mix makes it worse, not better.** The rise is
  smallest for a moderate fall in fiber numbers and grows again when small
  fibers dominate, as they do in the histology.
- **With that mix the model does match the published model's sizes:**
  thresholds of 2.0 to 2.4 mA at 2.0 mm and 5.4 to 6.7 mA at 4.4 mm
  (published: a 4 µV ECAP at 2.1 and 6.9 mA).
- **The sensory membrane is not the cause either.** The earlier papers the
  published model builds on use a sensory variant of MRG; with the one
  implemented here the rise is 305%, further from the published 232% than
  the MRG fiber's 272%.
- **What is left is something this model does not share with the published
  one.** The article does not say how the model's ECAP threshold and growth
  rate were read from its curve.
- **The comparison that matters is with the patients, and there the model
  fits:** the calibration reproduces their 179% with 2.0 to 2.1 mm of
  thinning. The 4.4 and 2.0 mm of the unfitted comparison are the published
  model's assumption, 2.4 mm apart.

## What this does and does not show

- It is a comparison of **summary statistics from one paper**, not of raw
  recordings. The paper's data are not public.
- The fit here is a plain hinge. The paper fits a curved transition with a
  stimulus-artifact term, and its percentages come from a mixed-effects model
  across pulse widths of 100–200 µs.
- **Pulses are monophasic up to the calibration,** which uses the patients'
  biphasic pulse. The first two stages use one cathode; the guarded cathode
  comes in with the fiber-population test.
- Which CSF thicknesses correspond to seated and supine is not known for
  these patients. The paper's own model uses 3.2 mm as its reference and
  varies the thickness between 2.0 and 4.4 mm; the calibration infers them.
- The tissue conductivities in the finite-element model were not checked
  against their sources (see [fem/README.md](../fem/README.md)).
- Neither the MRG fiber nor its sensory variant was checked number for
  number against its original implementation (see
  [mrg/README.md](../mrg/README.md)).
- With 300 simulated fibers the growth curve has steps; widening the sweep to
  twice the 10% current changes the two headline numbers by less than 6
  percentage points (65.4% and 295%). The wide population has 1,410.

## What is still open

- **The pulse-width response.** With the patients' pulse simulated in full,
  the MRG fiber is about twice too slow (551 against 258 µs), as the
  published model is (669 µs), and the sensory variant 1.7 times (438 µs).
  Both things proposed here earlier were done: the second phase is now
  simulated, which changed nothing, and the sensory membrane closes a third
  of the gap. What is left would have to come from something other than the
  fiber's membrane or the pulse: how the patients' chronaxie was measured
  (from ECAP thresholds across several programmed pulse widths), the fiber
  geometry, or the 12 patients, whose values span 32 to 1,295 µs.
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
python -m validation.calibrate --model mrg_sensory --reuse   # the calibration from stored features: seconds
python -m validation.calibrate --model mrg_sensory           # from scratch: half an hour, needs fem/data/fields_dense.npz
python -m validation.calibrate --model mrg --second-phase general --reuse   # the earlier ways to model the second phase (or: factor)
python -m validation.inference                               # neural posterior estimation on the calibrated fiber
python -m validation.pulse_shape [--part pulse_width] [--model sweeney]   # the second phase, in NEURON: ten minutes
python -m validation.pulse_shape --part surrogate [--model mrg_sensory]   # the networks' pulse-width response against NEURON
```

Rebuilding a simulator for the wide population needs NEURON: add `--build`,
`--check` or `--reference` to `validation.population` (10 minutes for the
Sweeney fiber, about 45 for MRG, and as long again for `--reference`).
`--refresh` puts a retrained network's thresholds into a built simulator.

The published numbers are in `data/brucker_hahn_2023.json`, transcribed from
the article text.
