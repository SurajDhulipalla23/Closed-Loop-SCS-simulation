# Neural surrogate for fiber activation thresholds

A small CNN ensemble that predicts the stimulus amplitude at which a myelinated
fiber fires, given the extracellular potential along the fiber and the pulse
width. It replaces a NEURON threshold search (about 1 s) with a prediction
(about 0.4 ms), which is what a closed-loop controller or a parameter sweep over
thousands of fibers needs.

![Median threshold error by test set and method](results/errors.png)

## Results

Median error in the predicted threshold against NEURON, with the 95th percentile
in brackets. All four test sets are held out from training.

| Test set | Cases | CNN ensemble | Boosted trees on hand features | Activating-function rule |
|---|---|---|---|---|
| Held out, same distribution | 1,200 | **0.09%** (0.3%) | 0.50% (2.1%) | 21.3% (49.6%) |
| Unseen configuration (tripolar) | 1,500 | **0.24%** (0.9%) | 0.77% (2.7%) | 22.2% (51.2%) |
| Unseen distance (12–16 mm) | 1,500 | **4.5%** (28.0%) | 7.4% (**19.5%**) | 27.0% (91.6%) |
| Unseen diameter (12–16 µm) | 1,500 | **0.13%** (0.7%) | 0.64% (7.2%) | 24.0% (50.0%) |

- **Accuracy.** On the first, second and fourth test sets the CNN is at the
  resolution of its labels: the threshold search brackets each label to 0.27%.
- **Where it breaks.** Electrodes 12–16 mm away are two to three times farther
  than anything in training (1–6 mm). Median error rises to 4.5% and the worst
  5% of cases exceed 28%, a heavier tail than the boosted trees (19.5%).
- **It knows when it is extrapolating.** The spread across ensemble members is
  77 times larger on the unseen-distance set than on the in-distribution test
  set, and it tracks the actual error across all test cases (Spearman 0.73).
- **Speed.** One NEURON threshold search takes 1.2 s on one core; one ensemble
  prediction takes 0.37 ms in a CPU batch. That is roughly 3,000 times faster.
  The two timings are not like for like: NEURON was timed with 10 searches
  running in parallel, the surrogate with PyTorch using all cores.

![Surrogate against NEURON thresholds for each test set](results/parity.png)

### Recruitment curves

Applied to the two fiber populations of `nerve_3D.py` (300 fibers each, the far
and near postures), the surrogate reproduces NEURON's recruitment curves to
within 1 percentage point at every amplitude. Both give 71.3% of far-posture
fibers and 100% of near-posture fibers recruited at 6 mA.

![Recruitment curves from NEURON and the surrogate](results/recruitment.png)

## Method

**Ground truth.** `simulate.py` finds each threshold in NEURON by doubling the
amplitude until the fiber fires, then bisecting. The fiber is a 51-node window
of the Sweeney model used in `nerve_3D.py`. Labels are computed at a 0.001 ms
time step, which is within about 1% of the converged value.

**Fields.** Point sources in a homogeneous medium (0.2 S/m): monopolar (cathodic
or anodic), bipolar, and tripolar guarded-cathode configurations. The dataset
has 16,500 thresholds; none were dropped.

| Split | Configurations | Fiber diameter | Electrode distance | Cases |
|---|---|---|---|---|
| Training distribution | monopolar, bipolar | 6–12 µm | 1–6 mm | 12,000 (80/10/10 train/val/test) |
| Unseen configuration | tripolar | 6–12 µm | 1–6 mm | 1,500 |
| Unseen distance | monopolar, bipolar | 6–12 µm | 12–16 mm | 1,500 |
| Unseen diameter | monopolar, bipolar | 12–16 µm | 1–6 mm | 1,500 |

Pulse width is log-uniform over 0.05–0.5 ms in every split.

**Input representation.** Two exact properties of the fiber model are built in
rather than learned:

1. *Only the second difference of the potential matters.* The field enters the
   cable equation through the second spatial difference of the potential at the
   nodes (the "drive"). Because internodal length scales with diameter, the
   node-to-node coupling is the same for every diameter, so the drive sequence
   and the pulse width fully determine the threshold. The model never sees the
   diameter. `tests/test_surrogate.py` checks this in NEURON.
2. *Threshold scales inversely with field strength.* The drive is split into a
   shape (peak magnitude 1) and a scale. The network sees only the shape and
   predicts `log10(threshold × scale)`.

This is why unseen diameters cost nothing: in the model's input space they are
not out of distribution.

**Model.** Four 1D convolutions (64 channels, kernel 5) over the 51-node drive
shape, global max and mean pooling, then an MLP that also takes the pulse
width. Reversing a fiber cannot change its threshold, so training uses random
flips and predictions are averaged over both orientations. Five models trained
from different seeds form the ensemble; their spread is the uncertainty.

**Baselines.**

- *Activating-function rule:* threshold = c · PWᵇ / (peak depolarizing drive),
  with c and b fitted on the training set. This is the classical heuristic.
- *Boosted trees:* gradient-boosted trees on eight hand-built summaries of the
  drive profile (values around the peak, lobe sums, lobe width, pulse width).

## Reproduce

```bash
pip install -r requirements.txt
nrnivmodl                          # compile sweeney.mod, from the repository root
pytest                             # physics checks, a few seconds
python -m surrogate.simulate       # dataset: ~30 min on 10 cores
python -m surrogate.recruitment    # recruitment ground truth: ~1 min
python -m surrogate.train          # train and evaluate: ~35 min on a laptop CPU
python -m surrogate.train --reuse  # re-evaluate the saved ensemble: seconds
```

The dataset and the trained ensemble are committed, so the last command works
without NEURON.

## Limitations

These are the limits of the surrogate described on this page. The first
three were lifted later, each with new NEURON data: finite-element fields in
[fem/](../fem/README.md), the MRG fiber and its sensory variant in
[mrg/](../mrg/README.md), and biphasic pulses in
[mrg/](../mrg/README.md#both-pulse-shapes).

- **Analytic fields only.** Training and testing use point sources in a
  homogeneous medium. The repository's COMSOL exports are not used because the
  potential in them is flat along the fibers.
- **One fiber model.** Sweeney nodes with perfectly insulating myelin. A more
  detailed model (for example MRG) needs a new dataset, and the diameter
  invariance used here is no longer exact.
- **Rectangular monophasic pulses.** No biphasic pulses, no pulse trains.
- **Thresholds, not waveforms.** The surrogate says whether a fiber fires, not
  what the recorded ECAP looks like.
- **Synthetic shifts.** The held-out sets vary one parameter range each. The
  unseen-distance set (thresholds of 27–612 mA) is a stress test outside the
  clinical range, not a realistic use case.
- **One data split, one training run.** No confidence intervals over seeds.
