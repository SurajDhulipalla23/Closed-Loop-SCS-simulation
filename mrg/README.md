# MRG fiber model

A second, more realistic model of the nerve fiber, selectable everywhere the
original one is used.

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
- **`fiber_models.py`** (repository root): one switch between the two fibers,
  used by the threshold search, the ECAP model, the fast simulator and the
  surrogate. `sweeney` remains the default and every earlier result is
  unchanged.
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
  fibers), which puts the calibrated model's ECAP chronaxie at 552 µs
  against 258 µs in patients:
  [validation/](../validation/README.md#calibration-to-the-patients).
- **The Sweeney node has finished responding** by the time the second phase
  starts, so its thresholds do not change.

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
nrnivmodl                              # compiles sweeney.mod and axnode.mod
python -m mrg.validate                 # implementation checks: about 20 minutes
python -m mrg.surrogate --simulate     # NEURON thresholds for training: about an hour on 9 cores
python -m mrg.surrogate                # train and evaluate: about 40 minutes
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
  model built on the same fiber (669 µs).
- **A straight fiber with identical internodes.** No branching into the gray
  matter, no change of diameter along the fiber. Collaterals lower thresholds
  in the dorsal columns and are not modelled.
