# Comparison with published human recordings

How the model's response to a posture change compares with ECAPs recorded in
patients. The reference is Brucker-Hahn et al., *J Neural Eng* 2023
([doi:10.1088/1741-2552/aceca4](https://doi.org/10.1088/1741-2552/aceca4)), an
open-access study of ECAP growth curves in spinal cord stimulation patients,
seated and supine, with its own computational model.

The model gets the drop in threshold right and overstates everything that
depends on how the ECAP is recorded.

![Rise in growth rate against drop in threshold for this model, the published model and patients](results/posture_comparison.png)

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

## Results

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
  above it because its recording is also more sensitive when the cord is close:
  in a homogeneous medium, a fiber's recorded signal falls off steeply with
  distance from the recording contacts. Patients show no such extra gain.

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

## What this does and does not show

- It is a comparison of **summary statistics from one paper**, not of raw
  recordings. The paper's data are not public.
- The fit here is a plain hinge. The paper fits a curved transition with a
  stimulus-artifact term, and its percentages come from a mixed-effects model
  across pulse widths of 100–200 µs. The model here uses one 100 µs monophasic
  pulse from a point source; the patients had biphasic guarded-cathode pulses.
- Which lead-to-fiber distances correspond to seated and supine is not known
  for these patients. The paper's own model varies the CSF thickness from 4.4
  to 2.0 mm.
- With 300 simulated fibers the growth curve has steps; widening the sweep to
  twice the 10% current changes the two headline numbers by less than 6
  percentage points (65.4% and 295%).

## What would fix the discrepancies

- **Recording gain and ECAP size:** a volume conductor with a CSF layer for
  both stimulation and recording, in place of the homogeneous medium. This is
  what the COMSOL re-run would provide.
- **Chronaxie:** a fiber model with realistic membrane dynamics, such as MRG.

## Reproduce

```bash
python -m validation.compare_posture                       # seconds; needs only numpy and matplotlib
python -m validation.compare_posture --strength-duration   # also re-runs the NEURON thresholds, about 3 minutes
```

The published numbers are in `data/brucker_hahn_2023.json`, transcribed from
the article text.
