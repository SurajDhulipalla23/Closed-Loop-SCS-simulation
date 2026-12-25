# Comparison with published human recordings

How the model's response to a posture change compares with ECAPs recorded in
patients. The reference is Brucker-Hahn et al., *J Neural Eng* 2023
([doi:10.1088/1741-2552/aceca4](https://doi.org/10.1088/1741-2552/aceca4)), an
open-access study of ECAP growth curves in spinal cord stimulation patients,
seated and supine, with its own computational model.

Two versions of the model are compared: the original, with a point source in a
uniform medium, and one with the layered finite-element field of
[fem/](../fem/README.md).

- Both get the drop in threshold with posture right.
- Both overstate how much steeper the ECAP grows when the cord is close. The
  layered field was expected to fix this and did not.
- The layered field does bring the absolute growth rates into the range seen
  in patients, and overshoots on thresholds: too low before, too high now.
- Neither changes the response to pulse width, which is far too fast.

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
  close, which lowers the growth rate there. That is the leading explanation
  for the rest and it has not been tested.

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

## What this does and does not show

- It is a comparison of **summary statistics from one paper**, not of raw
  recordings. The paper's data are not public.
- The fit here is a plain hinge. The paper fits a curved transition with a
  stimulus-artifact term, and its percentages come from a mixed-effects model
  across pulse widths of 100–200 µs. The model here uses one 100 µs monophasic
  pulse from a point source; the patients had biphasic guarded-cathode pulses.
- Which lead-to-fiber distances or CSF thicknesses correspond to seated and
  supine is not known for these patients. The paper's own model uses 3.2 mm as
  its reference and varies the thickness between 2.0 and 4.4 mm.
- The tissue conductivities in the finite-element model were not checked
  against their sources (see [fem/README.md](../fem/README.md)).
- With 300 simulated fibers the growth curve has steps; widening the sweep to
  twice the 10% current changes the two headline numbers by less than 6
  percentage points (65.4% and 295%).

## What would fix the discrepancies

- **Growth-rate rise and recruitment at equal ECAP:** a fiber population
  spread over the whole dorsal half of the cord with realistic densities, as
  in the published model (untested), and a fiber model with a longer action
  potential (partly tested above).
- **Thresholds and chronaxie:** a fiber model with realistic membrane
  dynamics, such as MRG, and the clinical pulse (biphasic, guarded cathode).
- **ECAP size:** the number of fibers the sample stands for, which is an
  assumption here, not a measurement.

## Reproduce

```bash
python -m validation.compare_posture                       # under a minute; needs only numpy, scipy and matplotlib
python -m validation.compare_posture --strength-duration   # also re-runs the NEURON thresholds, about 8 minutes
```

The published numbers are in `data/brucker_hahn_2023.json`, transcribed from
the article text.
