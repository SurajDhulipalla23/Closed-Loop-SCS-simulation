# How the model got here

The [top-level README](../README.md) leads with the calibrated model. This
page is the path to it: three generations of model, each kept because later
work was developed on it, and each superseded for anything on the patients'
scale.

| Generation | Field | Fibers | Where it is still used |
|---|---|---|---|
| 1 | Point source in a uniform medium | 300 Sweeney fibers of 9 ± 1 µm in a small block | The first surrogate and its test sets; the first controller results |
| 2 | Finite-element model of the spinal canal | The same small block | The Inceptiv-style threshold rule |
| 3 | The same field, the patients' electrodes and biphasic pulse | 1,410 fibers of 6 to 15.9 µm across the dorsal half of the cord: Sweeney, MRG, or the sensory variant of MRG | The calibration, the closed loop and the MCP server |

## How the model works

1. **Field.** The extracellular potential along each fiber for 1 mA of
   stimulus, from an analytic point source (`--field analytic`), the
   finite-element model (`--field fem`) or a COMSOL line export
   (`--field comsol`).
2. **Fibers.** 100 fibers at each of three electrode distances, or 20 at each
   of 15 sites in the dorsal columns with `--field fem`. Diameters are
   drawn from N(9, 1) µm limited to 6–12 µm. Each fiber is a chain of nodes of
   Ranvier with the Sweeney et al. (1987) mammalian sodium and leak currents
   (`sweeney.mod`), joined by perfectly insulated internodes 100 fiber
   diameters long. The comparison with patients also uses 1,410 fibers of 6
   to 15.9 µm across the dorsal half of the cord, the MRG double-cable
   fiber and its sensory variant ([mrg/](../mrg/README.md)).
3. **Stimulus.** The field is applied as a rectangular pulse and scaled by the
   stimulus current. The calibrated model uses the clinical pulse: a second
   phase of the opposite sign 30 µs after the first.
4. **Recording.** A tripolar electrode 35 mm from the stimulus records the
   centre contact minus the mean of two reference contacts. With the analytic
   field each node's membrane current is a point source in a homogeneous
   medium and the references are 4 mm either side; with `--field fem` the
   recording goes through the layered tissue by reciprocity and the references
   are the neighbouring contacts, 7 mm either side. The sum over fibers, scaled
   to 30,000 dorsal column fibers, is the ECAP; its amplitude is measured from
   the N1 trough to the P2 peak. The calibrated model records between two
   contacts, as the patients' systems did, and infers the fiber count.

## 1. A uniform medium: the same pulse is not the same dose

The spinal cord moves relative to the lead with posture. Moving the fibers
1.5 mm closer to the electrode takes a fixed 6 mA, 0.1 ms cathodic pulse from
recruiting 71% of the fibers to recruiting all of them.

| Posture | Electrode-to-fiber distance | Fibers recruited at 6 mA | ECAP amplitude (N1–P2) |
|---|---|---|---|
| Far | 4.5–5.5 mm | 214 / 300 (71%) | 230 µV |
| Near | 3.0–4.0 mm | 300 / 300 (100%) | 606 µV |

![Recruitment curves of the two postures, from NEURON and from the surrogate](../surrogate/results/recruitment.png)

This is the variation a closed-loop stimulator corrects. The absolute ECAP
amplitudes of this generation are far above patients', and the near-posture
ECAP is larger both because more fibers fire and because the recording
contacts are closer to them.

**The first surrogate** was trained here: a five-model CNN ensemble that
takes the extracellular potential along a fiber and the pulse width, and
predicts the amplitude at which the fiber fires. Median error against NEURON
on four held-out test sets:

| Test set | CNN ensemble | Boosted trees on hand features | Activating-function rule |
|---|---|---|---|
| Held out, same distribution | **0.09%** | 0.50% | 21.3% |
| Unseen electrode configuration (tripolar) | **0.24%** | 0.77% | 22.2% |
| Unseen electrode distance (12–16 mm) | **4.5%** | 7.4% | 27.0% |
| Unseen fiber diameter (12–16 µm) | **0.13%** | 0.64% | 24.0% |

- It reproduces both recruitment curves above to within 1 percentage point.
- Its uncertainty estimate is 77 times larger on the unseen-distance set, where
  its error is also largest.
- Fiber diameter never enters the model: in this fiber model the potentials at
  the nodes fully determine the threshold, which a test verifies in NEURON.

Details: [surrogate/README.md](../surrogate/README.md).

**The first controller results** are from this generation too: over a
60-second posture scenario, 62% of pulses within ±20% of the target ECAP
with a fixed current and 99% with feedback
([control/README.md](../control/README.md)).

## 2. A layered field

`fem/` solves the potential of one lead contact in a cross-section of the
spinal canal (cord, cerebrospinal fluid, dura, epidural tissue, bone) with
open-source tools, for 16 thicknesses of the fluid layer. It replaced a
COMSOL model whose exported field cannot activate the fibers
([comsol/README.md](../comsol/README.md)).

- **Checked against exact solutions:** 0.1% median error for a point source in
  uniform, direction-dependent and two-layer tissue. Mesh density, model
  length and grounding each change the result by under 0.6%.
- **The fluid layer shields the fibers.** At the same distance the layered
  field drives them 0.4 times as hard as a point source in a uniform medium.
  The first fibers fire at 4 mA with 2.0 mm of fluid and at 12 mA with 4.4 mm,
  against about 1 and 2.7 mA before. Patients' medians are 2.0 and 4.5 mA, so
  the model went from too excitable to not excitable enough.
- **One solve covers every electrode configuration.** The cross-section is the
  same at every level, so the field of any other contact is the same solution
  shifted along the lead.
- **The surrogate did not transfer for free.** On these fields, which it had
  never seen, its median error on the fiber population was 3.1%, with some
  cases off by 30%. Retraining with a quarter more data from those fields
  brought that to 0.10% with no loss on the original test sets.

Details: [fem/README.md](../fem/README.md). On this simulator the same
scenario gives 70% of pulses in the window with a fixed current and 98% with
feedback, and an Inceptiv-style rule, which acts on ECAP thresholds instead
of holding a target, was modelled: programmed just below perception, fixed
current drives the ECAP above the discomfort level on 25% of pulses and the
threshold rule on one pulse in 3,000. The rule's structure is published; its
step sizes are not, and are assumptions here.

## 3. Against patients, without fitting

Compared with ECAP growth curves from patients, seated and supine
(Brucker-Hahn et al., *J Neural Eng* 2023), using the published model's
three fluid-layer thicknesses and nothing fitted:

![Narrow against wide fiber population for each fiber model and electrode configuration](../validation/results/population_variants.png)

| Fluid layer thinning from 4.4 to 2.0 mm | ECAP threshold | ECAP growth rate |
|---|---|---|
| Finite-element model as first built (small block of similar fibers) | 68% lower | 433% higher |
| Fibers of 6 to 16 µm across the dorsal half of the cord | 69% lower | 212% higher |
| The same with the patients' electrodes (guarded cathode) | 70% lower | 357% higher |
| The same with the MRG fiber | 67% lower | 272% higher |
| The same with the sensory variant of MRG and the biphasic pulse | 67% lower | 305% higher |
| Published model | 72% lower | 232% higher |
| Patients, seated to supine (12) | 66% lower (95% CI 59 to 73) | 179% higher (95% CI 157 to 203) |

- **The drop in threshold agrees** in every version, with nothing fitted.
- **A realistic fiber population removes half or more of the growth-rate
  excess** in every version. The first version simulated a small block of
  near-identical fibers.
- **The match at 212% was partly luck:** it used one cathode. With the
  guarded cathode the patients had, the excess returns, and the MRG fiber
  removes about two thirds of it.
- **Three explanations for the rest were tested and ruled out.** The biphasic
  pulse changes the rise by about 1%. The diameter mix from histology makes
  it larger (367% to 402%), not smaller. The sensory membrane makes it
  larger too.
- **The calibration puts this in proportion:** the model reproduces the
  patients' 179% with the cord moving 2.0 to 2.1 mm. The 2.4 mm of this
  table is the published model's assumption, not a measurement.

That led to the calibration the README leads with:
[validation/README.md](../validation/README.md).

## Where it started

A course project on the Evoke system. The modeling section of the original
report, including the description of the COMSOL geometry and boundary
conditions, is in [original_report.md](original_report.md). Its ECAP values
came from an earlier version of the code in which the fibers had no ion
channels, and are superseded. The scripts and exports of that stage are in
[legacy/](../legacy/README.md) and [comsol/](../comsol/README.md).
