# Closed-loop ECAP control

A feedback controller that adjusts the stimulus current after every pulse to
hold the ECAP at a target while the spinal cord moves relative to the lead,
compared with ordinary fixed-current stimulation.

![Lead distance, stimulus current, ECAP and recruitment with and without feedback](results/closed_loop.png)

## Results

One 60-second scenario at 50 pulses per second (3,000 pulses): the patient lies
down, gets up, coughs and walks, with breathing and heartbeat throughout. The
current is programmed at 5.5 mA in the baseline posture, which gives the target
ECAP of 191 µV with 59% of fibers recruited.

| | Fixed current | Fixed-step controller | Proportional-step controller |
|---|---|---|---|
| Pulses within ±20% of target | 62.3% | 92.0% | **99.0%** |
| Pulses above 150% of target | 28.2% | 0.2% | **0.1%** |
| RMS ECAP error | 104% | 10.6% | **7.5%** |
| ECAP range | 128–642 µV | 105–308 µV | 100–297 µV |
| Current range | 5.5 mA | 1.1–6.6 mA | 1.2–7.0 mA |
| Fibers recruited | 35–100% | 5–75% | 9–73% |

- **Fixed current overstimulates when the cord moves closer.** Lying down
  triples the ECAP and recruits every fiber.
- **Feedback removes almost all of it.** The proportional-step controller keeps
  the ECAP in the window on 99% of pulses.
- **The cough is too fast to reject fully.** It lasts about ten pulses and the
  controller is always one pulse behind, so the ECAP still swings between 100
  and 297 µV around it.
- **A constant ECAP is not a constant recruitment.** With the cord close, the
  recording contacts are close too and every fiber produces a larger signal, so
  the controller reaches the same ECAP with about 15% of fibers instead of 59%.
  Whether the ECAP or the recruited fraction is the right thing to hold is a
  clinical question this model cannot answer. The size of this effect is
  overstated: a published model with tissue layers finds a ratio of about 2
  where this one finds about 6 (see [validation/README.md](../validation/README.md)).

## Two controllers

Both are integral controllers: each pulse, they move the current in the
direction that reduces the ECAP error.

- **Fixed step.** The current changes by an amount in mA proportional to the
  error. The ECAP grows about five times more steeply per mA with the cord at
  3.5 mm than at 5.4 mm (253 versus 50 µV/mA), so a step sized for one posture
  is too timid or too violent for the other.
- **Proportional step.** The current changes by a percentage proportional to
  the error. A closer cord needs less current and responds more steeply, and
  the two effects nearly cancel: the ECAP's growth per relative change in
  current varies by only about a third across the same postures (339 to
  456 µV). One gain then suits every posture.

![RMS ECAP error against loop gain for both controllers](results/gain_sweep.png)

The gain sweep shows the consequence. The proportional-step controller keeps
the RMS error under 10% for any gain from 0.25 to 1.25. The fixed-step
controller is at its best (10.6%) only near a gain of 0.25 and degrades quickly
above 0.3, because a gain that is moderate in the baseline posture is too high
once the patient lies down.

The comparison favours the baseline: the fixed-step result uses the best gain
found by the sweep on this scenario, while the proportional-step gain (0.5) was
fixed beforehand. Its own best gain is 0.7, with 7.2% error.

## The fast simulator

The full model in `nerve_3D.py` takes about six minutes per pulse. The
controller runs against a simulator that takes about half a millisecond
(`plant.py`):

1. **Which fibers fire** comes from the neural surrogate: thresholds for all
   300 fibers on a grid of distances, 12,300 predictions in seconds.
2. **What each firing fiber contributes** is a single-fiber waveform recorded
   once in NEURON and stored on a grid of recording distances.
3. **When it fires** is a delay measured in NEURON as a function of distance
   and of how far above threshold the stimulus is, applied as a time shift.

The ECAP is the sum of the shifted waveforms of the fibers that fire. Against
full `nerve_3D.py` runs at five operating points:

| Posture | Current | Fibers firing (simulator / full model) | ECAP (simulator / full model) | Error |
|---|---|---|---|---|
| Far | 4.5 mA | 106 / 106 | 152.8 / 145.5 µV | +5.0% |
| Far | 6.0 mA | 214 / 214 | 232.9 / 229.6 µV | +1.4% |
| Far | 8.0 mA | 283 / 283 | 271.7 / 271.3 µV | +0.1% |
| Near | 2.0 mA | 131 / 131 | 325.2 / 334.1 µV | −2.7% |
| Near | 6.0 mA | 300 / 300 | 602.1 / 606.1 µV | −0.7% |

Step 3 matters. Without the firing delay the simulator overstated the
far-posture ECAP by 26–34%, because fibers driven just above threshold fire
later and their signals add up less coherently.

## Reproduce

```bash
python -m control.simulate     # scenario, gain sweep and figures: about 2 minutes
python -m control.plant        # rebuild the simulator: about 10 minutes, needs NEURON
pytest tests/test_control.py
```

The built simulator is committed, so the first command needs neither NEURON nor
PyTorch.

## Limitations

- **Simulation only, on a synthetic scenario.** The baseline and lying-down
  distances are the README's two postures; the timing and the smaller movements
  are invented.
- **Not the Evoke's algorithm.** These are textbook integral controllers, not a
  reproduction of any device's control law.
- **The simulator inherits the model's limits:** an analytic field in a
  homogeneous medium, one fiber model, monophasic pulses. It was checked at
  five operating points, all in the far and near postures.
- **Idealized measurement.** Gaussian noise of 5 µV, no stimulus artifact, no
  dropped or corrupted measurements, and the ECAP is available one pulse later.
- **The ±20% window and the 150% overstimulation level are modelling choices,**
  not clinical thresholds.
- **A staircase plant.** With 300 simulated fibers the ECAP changes in small
  jumps as individual fibers are recruited, which adds jitter a real nerve
  would not have.
