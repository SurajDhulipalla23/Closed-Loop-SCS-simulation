"""How much larger is one fiber's recorded signal when the cord is closer?

    python -m validation.recording_gain      # seconds; needs NEURON

A diagnostic for the growth-rate discrepancy in validation/README.md. One
9 um fiber is fired in the finite-element model and its signal is computed at
three CSF thicknesses, for three recording configurations, and with the
action potential stretched in space (as a slower membrane would make it).
"""
import numpy as np

CSF_MM = (2.0, 3.2, 4.4)
STRETCH = (1.0, 2.0, 4.0)
PITCH = 7.0
RECORDINGS = {"three contacts": ((0, 1), (-PITCH, -0.5), (PITCH, -0.5)),
              "two contacts": ((0, 1), (PITCH, -1)),
              "one contact": ((0, 1),)}


def main():
    import nerve_3D as model
    from fem import fields
    from neuron import h

    model.load_mechanisms()
    field, site = fields.load(), 0
    fiber = model.Fiber(0, 9.0)
    stimulus = -30.0 * model.fem_potential(site, 3.2, fiber.z)
    t_vec = h.Vector().record(h._ref_t, model.REC_DT)
    h.dt = model.DT
    h.finitialize(model.V_REST)
    h.continuerun(model.STIM_DELAY)
    fiber.set_field(stimulus)
    h.continuerun(model.STIM_DELAY + model.STIM_DUR)
    fiber.set_field(np.zeros_like(stimulus))
    h.continuerun(model.TSTOP)
    t, currents = np.array(t_vec), fiber.node_currents()
    after = t > model.STIM_DELAY + model.STIM_DUR + 0.3

    def amplitude_nv(dcsf, contacts, stretch):
        z = (fiber.z - model.Z_REC) * stretch
        wave = (currents * field.potential(z, site, dcsf, contacts)[:, None]).sum(axis=0)[after] * 1e6
        trough = int(np.argmin(wave))
        return wave[trough:].max() - wave[trough]

    print(f"{'action potential':18s}{'recording':16s}" + "".join(f"{d:>8.1f} mm" for d in CSF_MM) + "   2.0 vs 3.2   2.0 vs 4.4")
    for stretch in STRETCH:
        for name, contacts in RECORDINGS.items():
            a = [amplitude_nv(d, contacts, stretch) for d in CSF_MM]
            print(f"{f'{stretch:g}x as long':18s}{name:16s}" + "".join(f"{v:8.1f} nV" for v in a)
                  + f"{a[0] / a[1]:11.2f}x{a[0] / a[2]:12.2f}x")


if __name__ == "__main__":
    main()
