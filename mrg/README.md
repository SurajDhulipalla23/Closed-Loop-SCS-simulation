# MRG fiber model

A second, more realistic model of the nerve fiber, selectable everywhere the
original one is used, and a sensory variant of it.

The original fiber (Sweeney et al. 1987) is a chain of nodes joined by
resistors: the myelin is a perfect insulator and the node has sodium and leak
channels only. It responds to pulse width about ten times too fast: a
chronaxie of 24 µs against a median of 258 µs in patients
([validation/](../validation/README.md)). No change to the field or the fiber
population can fix that, because it is a property of the membrane.

The MRG model (McIntyre, Richardson and Grill, *J Neurophysiol* 2002) is the
one most stimulation models use. Its myelin is leaky and capacitive, the axon
under it has its own membrane, and the node carries fast and persistent
sodium and slow potassium currents.

## What was built

- **`axnode.mod`** (repository root): the node's channels, written from the
  equations in the paper.
- **`mrg/fiber.py`**: the cable. Each internode is ten compartments (myelin
  attachment, paranode, six internodal segments, mirrored), with the axon and
  the myelin as separate conductors and a thin fluid layer between them.
- **Any diameter from 5.7 to 16 µm.** The paper gives the geometry for nine
  diameters; values between them are interpolated linearly.
- **`fiber_models.py`** (repository root): one switch between the fibers
  (`sweeney`, `mrg`, `mrg_sensory`), used by the threshold search, the ECAP
  model, the fast simulator and the surrogate. `sweeney` remains the default
  and every earlier result is unchanged.
- **A sensory variant** (`axnode_sensory.mod`, `axinter_sensory.mod`,
  `variant="sensory"` in `fiber.py`): [below](#the-sensory-variant).
- **Recording.** A myelinated fiber passes current to the tissue through its
  myelin as well as its nodes. That current is computed for every compartment
  from charge conservation along the axon, so the recorded signal includes
  all of it.

## Is it implemented correctly?

`python -m mrg.validate` writes `results/validation.json`.

| Fiber diameter | Conduction velocity | Velocity per µm |
|---|---|---|
| 5.7 µm | 24.5 m/s | 4.3 |
| 8.7 µm | 45.7 m/s | 5.3 |
| 10 µm | 53.6 m/s | 5.4 |
| 12.8 µm | 68.6 m/s | 5.4 |
| 16 µm | 89.7 m/s | 5.6 |

- **Conduction velocity** rises with diameter at 4.3 to 5.6 m/s per µm,
  close to the classic 4.5 to 6 m/s per µm of mammalian myelinated fibers.
- **Action potential:** peaks at +29 mV, 0.30 ms wide at half height, and is
  followed by a depolarizing afterpotential of 16 to 19 mV, the feature the
  model was designed to reproduce.
- **Time step.** The pipeline uses 2.5 µs. Against 0.5 µs, thresholds are
  0.6% higher and velocity 4% lower. At 5 µs those are 1.4% and 8%.
- **Recorded current, two ways.** Current through the myelin from charge
  conservation, and directly from the myelin's conductance and capacitance,
  agree to 7 parts in a billion. A fiber's currents sum to zero to rounding
  error, as they must.
- **Field between the nodes.** Thresholds use the field at the nodes,
  interpolated to the compartments between them. Against the field evaluated
  at every compartment, thresholds differ by under 1%.

### Pulse width

One fiber at the top of the dorsal columns, 3.2 mm of CSF, in the
finite-element field:

| | MRG | Sweeney | Patients (median, range) |
|---|---|---|---|
| Chronaxie, 9 µm fiber | 470 µs | 23 µs | 258 µs (32 to 1295) |
| Chronaxie, 13 µm fiber | 437 µs | 22 µs | |
| Threshold at 100 µs, 9 µm fiber | about 5 mA | about 11 mA | |

The MRG fiber is about twice as excitable and its response to pulse width is
on the patients' scale instead of ten times too fast. These are single
fibers and a single cathodic phase.

**The patients' pulse had a second, anodic phase 30 µs after the first, and
on this fiber that matters** (`python -m validation.pulse_shape`, 60 fibers
of 7 to 15 µm):

| Pulse width per phase | 90 µs | 100 µs | 120 µs | 150 µs | 200 µs | 300 µs |
|---|---|---|---|---|---|---|
| Threshold with the second phase, MRG | +18% | +17% | +15% | +13% | +10% | +6% |
| The same, Sweeney | no change at any pulse width, to the 0.3% resolution of the threshold search | | | | | |

- **The second phase arrives while the MRG node is still charging** and
  takes back part of what a short pulse did. Long pulses lose less.
- **That lengthens the chronaxie from 456 to 759 µs** (median over those
  fibers), which puts the calibrated model's ECAP chronaxie at 551 µs
  against 258 µs in patients:
  [validation/](../validation/README.md#calibration-to-the-patients).
- **The Sweeney node has finished responding** by the time the second phase
  starts, so its thresholds do not change.

## The sensory variant

The MRG fiber was fitted to motor fibers. Dorsal column fibers are sensory,
and Gaines et al. (*J Comput Neurosci* 2018) published a sensory version of
the same double-cable fiber: different sodium kinetics and fast potassium
channels at the node, and potassium and HCN channels under the myelin, where
the MRG fiber is passive. It was implemented here from the published
parameters (the geometry is unchanged), to test whether the membrane type
explains the model's slow response to pulse width.

`python -m mrg.validate --fiber mrg_sensory` writes
`results/validation_sensory.json`.

| | MRG | Sensory variant |
|---|---|---|
| Resting potential at the node | −80 mV, set | −79.355 mV after settling (published: −79.3565) |
| Conduction velocity, 10 µm fiber | 53.6 m/s | 51.8 m/s |
| Velocity per µm, 5.7 to 16 µm | 4.3 to 5.6 | 4.2 to 5.4 |
| Action potential width at half height | 0.30 ms | 0.19 ms |
| Threshold at a 2.5 µs step against 1 µs | | 0.5% higher |
| Single-fiber chronaxie, cathodic phase | 393 µs | 348 µs |
| Single-fiber chronaxie, biphasic pulse | 592 µs | 503 µs |
| NEURON time per biphasic threshold | 6.0 s | 7.8 s |

Chronaxies are medians over ten fibers of 7 to 15 µm at the top of the
dorsal columns, with 2 and 4 mm of CSF, the guarded cathode and the
calibration's six pulse widths.

- **The fiber has no single resting potential.** The HCN channels hold the
  membrane under the myelin 2 mV above the node, so every run starts from a
  500 ms settling period instead of a set voltage. After it nothing drifts
  (under a microvolt in 20 ms).
- **It is faster to respond, but not by much.** Its chronaxie is 8% to 16%
  shorter than the MRG fiber's for one phase and 10% to 29% shorter for the
  biphasic pulse. Its thresholds are 4% higher at 90 µs and 7% higher at
  300 µs.
- **That does not close the gap to the patients:** the calibration with this
  fiber is in [validation/](../validation/README.md#calibration-to-the-patients).
- **Not checked against the authors' code,** like the MRG fiber: parameters
  from the paper, behaviour checked against what the paper describes.

## The surrogate, retrained

The network is the one in [surrogate/](../surrogate/README.md) with one more
input. For the Sweeney fiber the field at the nodes and the pulse width
determine the threshold whatever the diameter. For the MRG fiber they do not:
node, paranode and internode each scale differently with diameter. So the
diameter is given to the network, and a second ensemble was trained without
it to measure what that input is worth.

Training data: 3,600 NEURON thresholds in finite-element fields (every site
across the dorsal half of the cord, every CSF thickness, three electrode
configurations, diameters 5.7 to 16 µm, pulse widths 50 to 500 µs), of which
2,880 are used for training. Two further sets of 300 were never trained on.

| Median error (95th percentile) | With diameter | Without diameter |
|---|---|---|
| Held out, same distribution | 0.74% (2.2) | 2.1% (13.6) |
| Unseen electrode configuration (guarded cathode) | 1.03% (2.7) | 35% (54) |
| Unseen fiber sites (every sixth site) | 0.72% (2.5) | 2.4% (11.3) |

- **The diameter input is what makes the surrogate transfer.** Without it
  the network is three times worse on fields like its training set and fails
  on the guarded cathode, the configuration the clinical comparison needs.
- **Accuracy is lower than for the Sweeney fiber** (0.1 to 0.4% there). The
  training set is a fifth of the size, and the largest error is 5%. It is
  small against the effects studied with it: posture changes thresholds by
  40 to 70%.
- **Speed:** 3.5 s of processor time per threshold in NEURON, 1 ms from the
  surrogate.
- **In the population the simulator uses,** against NEURON for 600 fibers in
  the guarded-cathode field: median error 0.83%, 95th percentile 2.6%, largest
  6.0%, mean +0.05% (no bias).

The trained ensemble is `results/model.pt`; the one without the diameter
input is `results/model_without_diameter.pt`.

### How many simulations it needs

![Median and 95th-percentile error against the number of NEURON thresholds trained on](results/learning_curve.png)

The same network was trained on 90 to 2,880 of the thresholds, with the same
number of gradient steps and the same held-out sets each time
(`python -m mrg.surrogate --learning-curve`, three networks per size).

| NEURON thresholds trained on | 90 | 360 | 2,880 |
|---|---|---|---|
| NEURON processor time | 12 minutes | 49 minutes | 6.5 hours |
| Median error, three held-out sets | 1.2% to 1.5% | 0.8% to 1.2% | 0.7% to 0.9% |
| 95th percentile | 6% to 10% | 3% to 4% | 2% to 3% |
| Largest error | 15% to 30% | 9% to 19% | 4% to 6% |

- **A typical threshold is within 1.5% after 90 simulations.** The network
  is given the field's driving term and predicts a scale-free threshold, so
  most of the physics is in the input and little has to be learned.
- **More simulations buy the tail, not the median.** Thirty-two times the
  data lowers the median error by 40% to 50% and the largest error three-
  to eight-fold.

### Both pulse shapes

Clinical pulses are biphasic: the stimulating phase is followed, 30 µs
later, by an equal phase of the opposite sign. The same 4,200 cases were
simulated again with that second phase
(`python -m mrg.surrogate --simulate --biphasic`), and one network was
trained on both sets with the pulse shape as a further input
(`--pulse-shape`, `results/model_pulse_shape.pt`).

| Median error (95th percentile) | Cathodic phase | Biphasic | Biphasic, from the one-phase network |
|---|---|---|---|
| Held out, same distribution | 0.51% (1.5) | 0.64% (2.3) | 14% (108) |
| Unseen electrode configuration (guarded cathode) | 1.24% (3.3) | 0.89% (3.9) | 9.4% (20) |
| Unseen fiber sites | 0.54% (1.5) | 0.60% (2.4) | 15% (108) |

- **One network covers both pulses** with the accuracy the one-phase network
  had on its own.
- **The second phase is not a constant factor.** It raises the threshold by
  11% in the median case and lowers it by up to 46% in others: fibers that
  sit nearer an anode of the first phase are excited by the second, when
  that contact becomes a cathode.

The sensory variant has its own network for the biphasic pulse
(`results/model_sensory.pt`): 0.79%, 2.3% and 0.81% on the three sets.

### The networks the calibration uses

The guarded cathode, which the patients had, is deliberately kept out of
training: it is the test of whether the networks transfer. For the
calibration that is the wrong network to use. Its pulse-width prediction
moves by about 50 µs for every 1% that thresholds at 100 µs are off against
those at 200 µs, and the general network's errors on that configuration,
though under 1%, change sign across pulse widths.

So a second stage adds NEURON thresholds of the calibration's own population
with the guarded cathode and the biphasic pulse: 1,500 per fiber type, half
of them from the most excitable fifth of the fibers, which set the ECAP
threshold (`python -m mrg.surrogate --simulate --population`, then
`--population`; `results/model_population.pt` and
`results/model_sensory_population.pt`). Every fifth fiber of the population
is kept out of that training.

| Median error (95th percentile), biphasic pulse | MRG, general network | MRG, with population cases | Sensory, general | Sensory, with population cases |
|---|---|---|---|---|
| The calibration's population, fibers never trained on | 0.88% (2.4) | 0.45% (1.0) | 2.6% (11) | 0.45% (1.1) |
| The same, most excitable fifth | 0.83% (2.2) | 0.39% (1.0) | 2.6% (4.1) | 0.40% (1.0) |
| Held out, general distribution | 0.64% (2.3) | 0.61% (2.1) | 0.79% (2.8) | 0.59% (2.2) |
| Unseen fiber sites | 0.60% (2.4) | 0.59% (2.3) | 0.81% (2.8) | 0.57% (2.2) |

And the check that matters, in NEURON, on the 40 most excitable of those
unseen fibers at each of two CSF thicknesses, at 100, 150 and 200 µs
(`python -m validation.pulse_shape --part surrogate`):

| Chronaxie of those fibers | MRG | Sensory variant |
|---|---|---|
| NEURON | 597 µs | 511 µs |
| Network with population cases | 587 µs | 498 µs |
| General network | 677 µs | 472 µs |
| One-phase network times a measured factor (the earlier shortcut) | 550 µs | |
| Error of the network with population cases at 100, 150, 200 µs | +0.1%, +0.1%, +0.1% | +0.1%, +0.1%, +0.1% |
| The same for the general network | +1.1%, +0.4%, −0.2% | −2.8%, −2.3%, −1.9% |

- **The second stage halves the error where the calibration works** and
  costs nothing elsewhere.
- **It removes the tilt across pulse widths,** which is what the chronaxie
  depends on: the networks are now within 3% of NEURON on it, where the
  general ones were off by 13% (MRG) and 8% (sensory).
- **The transfer test stands as it was.** The table of the general network
  above is unchanged; the calibration network is a different file.

## The fast simulator on the MRG fiber

`control/data/plant_population_mrg_clinical.npz` is the fast ECAP simulator
of [control/](../control/README.md) rebuilt on this fiber: surrogate
thresholds, stored single-fiber waveforms and firing delays for 1,410 fibers
of 6 to 15.9 µm across the dorsal half of the cord, with a guarded cathode
and a bipolar recording. Against a full NEURON run of all 1,410 fibers at
two operating points:

| CSF thickness, current | Full model | Fast simulator |
|---|---|---|
| 2.0 mm, 3.8 mA | 198.3 µV, 294 fibers firing | 200.9 µV, 295 fibers |
| 4.4 mm, 10.3 mA | 133.5 µV, 319 fibers firing | 133.0 µV, 316 fibers |

The full run takes about an hour on eight cores; the simulator answers in
milliseconds. What it shows about posture and pulse width is in
[validation/](../validation/README.md).

## Reproduce

```bash
nrnivmodl                              # compiles the four .mod files
python -m mrg.validate                 # implementation checks: about 20 minutes
python -m mrg.validate --fiber mrg_sensory
python -m mrg.surrogate --simulate     # NEURON thresholds for training: about an hour on 9 cores
python -m mrg.surrogate                # train and evaluate: about 40 minutes
python -m mrg.surrogate --learning-curve                             # about an hour
python -m mrg.surrogate --simulate --biphasic                        # the same cases with the second phase
python -m mrg.surrogate --pulse-shape                                # one network for both pulses
python -m mrg.surrogate --simulate --biphasic --fiber mrg_sensory    # the sensory variant
python -m mrg.surrogate --fiber mrg_sensory
python -m mrg.surrogate --simulate --population [--fiber mrg_sensory]   # the calibration's own fibers: half an hour each
python -m mrg.surrogate --population [--fiber mrg_sensory] --processes 5
python -m validation.pulse_shape --part surrogate [--model mrg_sensory]  # the pulse-width check in NEURON
python -m validation.population --build --model mrg --configuration clinical   # fast simulator on the MRG fiber
pytest tests/test_mrg.py
```

## Limitations

- **Not checked number for number against the original.** The equations and
  geometry are from the paper, and the model behaves as the paper describes
  (velocity, spike shape, afterpotential), but it was not run side by side
  with the authors' code.
- **Body temperature only.** Rate constants are for 37 °C, as published.
- **Time step.** At 2.5 µs conduction is 4% slow, which shifts the ECAP's
  latency slightly. Thresholds, which everything else depends on, are within
  1%.
- **Slower than the Sweeney fiber in NEURON:** 3.5 seconds of processor time
  per threshold against 1.0, and a full ECAP run takes correspondingly
  longer. That is what makes its surrogate worth having.
- **Too slow with a biphasic pulse.** The chronaxie is about twice the
  patients' median once the second phase is included, as in the published
  model built on the same fiber (669 µs). The sensory variant is 15% faster
  and still far off.
- **The sensory variant is from the paper's parameter table,** not from the
  authors' code, and only its biphasic thresholds have a surrogate.
- **A straight fiber with identical internodes.** No branching into the gray
  matter, no change of diameter along the fiber. Collaterals lower thresholds
  in the dorsal columns and are not modelled.
