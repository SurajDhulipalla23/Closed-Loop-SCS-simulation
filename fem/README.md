# Finite-element field model

An open-source volume conductor model of the spinal canal with an epidural
lead. It replaces the two fields the repository had before: a point source in
a uniform medium, and a COMSOL export that cannot activate the fibers (see the
main README). It provides both the stimulation field and the recording
sensitivity, for any thickness of the fluid layer between the lead and the
cord.

Built with [gmsh](https://gmsh.info) (mesh),
[scikit-fem](https://github.com/kinnala/scikit-fem) (assembly) and
[pyamg](https://github.com/pyamg/pyamg) (solver). The solved fields are
committed, so everything downstream needs only numpy and scipy.

## What is modelled

| Tissue | Conductivity (S/m) |
|---|---|
| Gray matter | 0.23 |
| White matter | 0.083 across the cord, 0.60 along it |
| Cerebrospinal fluid (CSF) | 1.70 |
| Dura | 0.60 |
| Epidural tissue | 0.25 |
| Bone | 0.02 |
| Surrounding tissue | 0.25 |
| Encapsulation around the lead | 0.089 |

- **Lead:** 1.3 mm diameter, on the midline just outside the dura, with 3 mm
  contacts 7 mm apart and a 0.3 mm encapsulation layer. These dimensions and
  the encapsulation conductivity are from Brucker-Hahn et al. (2023).
- **Posture:** one number, the dorsal CSF thickness. The cord moves inside the
  dural sac. Fields are solved for 1.5 to 5.25 mm in 0.25 mm steps and
  interpolated between. The published model uses 2.0, 3.2 and 4.4 mm; those
  three are the postures every result here is reported at.
- **Fibers:** 300, at 15 sites in a block of the dorsal columns (0.2 to 1.0 mm
  from the midline, 0.2 to 1.8 mm below the surface), 20 per site. A second
  set of fields covers 47 sites across the white matter of the dorsal half of
  the cord, on the same 0.4 mm grid out to 3.8 mm from the midline and 2.6 mm
  deep; [validation/](../validation/README.md) uses it to test what the
  choice of population does. Where the two sets share a site, their fields
  agree to 0.2% of the peak.
- **Source:** 1 mA spread evenly over one contact, with the outside of the
  model grounded.

The cross-section is the same at every level of the cord. That has two
consequences:

1. The mesh is a 2D triangulation extruded along the cord: fine across the
   cord (0.1 to 0.3 mm near the lead and fibers), coarse along it. One posture
   is 2.1 million elements and solves in 15 seconds.
2. The field of any other contact is the same solution shifted along the lead.
   One solve per posture therefore gives every electrode configuration
   (bipolar, guarded cathode) and every recording configuration, by
   superposition and reciprocity.

## Is the solver right?

Against exact solutions for a point source, on a block with 0.5 mm elements,
3 to 6 mm from the source:

| Case | Median error |
|---|---|
| Uniform medium | 0.09% |
| Tissue conducting 7 times better along the cord (white matter) | 0.13% |
| Flat interface between two tissues (8.5-fold contrast) | 0.07% |

The error falls about four-fold when the element size is halved, as it should
for linear elements.

On the spinal-canal model at 3.2 mm of CSF, changing one setting at a time:

| Change | Effect on the stimulation drive | Effect on the recording sensitivity |
|---|---|---|
| Cross-section mesh 1.7 times finer (5.6 M elements) | within 0.4% | within 0.3% |
| Layers along the cord twice as fine | within 0.2% | within 0.1% |
| Model 280 mm long instead of 180 mm | within 0.2% | within 0.3% |
| Ends of the model not grounded | within 0.5% | within 0.6% |

## What the layers change

At 3.2 mm of CSF the nearest fibers are 4.9 mm from the lead axis. The
potential there is the same as a point source in the uniform medium would give
(82 mV per mA), but it is much flatter along the cord, because the CSF spreads
the current. Fibers respond to the curvature of the potential, not its size,
so they are driven 0.41 times as hard.

| Dorsal CSF | Lowest threshold | 10% of fibers recruited | Median threshold |
|---|---|---|---|
| 2.0 mm | 4.2 mA | 6.1 mA | 13.4 mA |
| 3.2 mm | 7.4 mA | 11.1 mA | 21.4 mA |
| 4.4 mm | 11.8 mA | 17.4 mA | 30.7 mA |

Thresholds from NEURON, 0.1 ms cathodic pulse on one contact. In the uniform
medium the first fibers fired at about 1 and 2.7 mA in the near and far
postures; patients' ECAP thresholds have medians of 2.0 mA (supine) and 4.5 mA
(seated). The uniform medium was too easy to stimulate and this model is too
hard. See [validation/README.md](../validation/README.md) for the full
comparison.

## The surrogate on fields it had never seen

The threshold surrogate in `surrogate/` was trained only on point sources in a
uniform medium. `fem/surrogate.py` tests it on finite-element fields, then
trains the same network on both (9,600 point-source cases plus 2,400
finite-element cases) and tests again. Median error against NEURON (95th
percentile in brackets):

| Test set | Trained on point sources | Trained on both |
|---|---|---|
| Point sources: held out, same distribution | 0.09% (0.3) | 0.09% (0.4) |
| Point sources: unseen configuration | 0.24% (0.9) | 0.15% (0.5) |
| Point sources: unseen distance (12–16 mm) | 4.50% (28.0) | 0.44% (3.8) |
| Point sources: unseen diameter | 0.13% (0.7) | 0.12% (0.7) |
| Finite element: held out, same distribution | 0.43% (23.3) | 0.12% (0.5) |
| Finite element: unseen configuration (guarded cathode) | 0.19% (0.5) | 0.35% (0.6) |
| Finite element: unseen diameter (12–16 µm) | 0.23% (22.2) | 0.13% (0.6) |
| Finite element: the 300-fiber population, three postures | 3.13% (12.8) | 0.10% (0.3) |

- **Without retraining it was not usable here.** Most finite-element cases
  were fine, but about one in twenty was off by more than 20%, and the
  population the simulator needs was off by 3% in the median and up to 30%.
- **Its uncertainty warned only partly.** On the population its ensemble
  spread was 65 times the in-distribution value. On the random finite-element
  cases it rose only about five-fold, so some of the large errors were not
  flagged.
- **A quarter more training data fixed it, and helped elsewhere.** The old
  weak spot, point sources 12 to 16 mm away, improved ten-fold, because a flat
  finite-element field resembles a distant point source.
- **One set got slightly worse:** the guarded cathode, from 0.19% to 0.35%.

The retrained ensemble is `fem/results/model.pt`. The original in
`surrogate/results/model.pt` is unchanged, and so are the results built on it.

## Reproduce

```bash
python -m fem.build                  # solve the fields: about 5 minutes
python -m fem.build --dorsal-half    # the same for 47 sites across the dorsal half of the cord
python -m fem.build --dense          # 737 points filling the cells of those sites (5 MB, not kept in git)
python -m fem.thresholds             # NEURON thresholds of the population: about 3 minutes
python -m fem.surrogate --simulate   # NEURON training data: about 10 minutes
python -m fem.surrogate              # train and evaluate: about 35 minutes
python nerve_3D.py --condition near --field fem
pytest tests/test_fem.py
```

Only the `fem.build` commands need gmsh, scikit-fem and pyamg.

## Layout

| File | Purpose |
|---|---|
| `solve.py` | The solver: extruded mesh, assembly, sources, linear solve |
| `geometry.py` | The cross-section, its tissues and its mesh |
| `build.py` | Solves every posture and writes `data/fields.npz` (or `fields_dorsal_half.npz`, `fields_dense.npz`) |
| `fields.py` | Reads the solved fields; any contact configuration by superposition |
| `population.py` | The fiber populations, their stimulus fields, and the weights that turn one population into another |
| `thresholds.py`, `surrogate.py` | NEURON thresholds and the retrained surrogate |

## Limitations

- **The conductivities were not checked against their sources.** They are the
  values in common use in spinal cord stimulation models; the paper this
  repository compares against takes its own from Anaya et al. (2020), whose
  table could not be retrieved. Only the encapsulation value was read from
  the paper directly.
- **The anatomy is schematic.** Elliptical cord, gray matter as three
  ellipses, a ring of bone with no discs or gaps, no dorsal roots, and
  dimensions typical of the lower thoracic cord, not measured from anyone.
- **Contacts inject current evenly** over their surface. A metal contact is at
  one potential and passive contacts shunt a little current; neither is
  modelled.
- **A straight lead and an unchanging cross-section** are what make the
  shifted-copy shortcut exact. A curved or off-midline lead would need a full
  3D mesh.
- **The default fiber block is small and evenly populated:** 2 mm wide
  (mirrored), 1.8 mm deep. The published model spreads fibers over the whole
  dorsal half of the cord, and that matters: see
  [validation/](../validation/README.md#the-fiber-population). The calibrated
  closed-loop results in [control/](../control/README.md#on-the-calibrated-model)
  use the whole dorsal half.
- **Quasi-static and resistive:** no capacitance, no frequency dependence.
- **Posture changes only the CSF thickness.** The cord does not rotate or
  change shape.
