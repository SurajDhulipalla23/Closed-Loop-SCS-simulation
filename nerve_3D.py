"""ECAP model of the Evoke closed-loop spinal cord stimulator.

Pipeline
    extracellular potential along each fiber (finite-element model of the
    spinal canal, an analytic point source, or a COMSOL line export)
    -> population of myelinated A-beta fibers (Sweeney et al. 1987 nodes)
    -> tripolar recording of the evoked compound action potential (ECAP).

Setup (once, from this folder):
    nrnivmodl                     # compiles sweeney.mod

Run:
    python nerve_3D.py --condition far
    python nerve_3D.py --condition near --field analytic --save ecap_near.png
    python nerve_3D.py --condition near --field fem
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from scipy.stats import truncnorm

import neuron
from neuron import h

HERE = Path(__file__).resolve().parent
h.load_file("stdrun.hoc")

# --- Fiber model (Sweeney, Mortimer & Durand 1987) -------------------------
V_REST = -80.0        # [mV] resting membrane potential
RHO_A = 54.7          # [ohm*cm] axoplasmic resistivity
C_M = 2.5             # [uF/cm2] nodal membrane capacitance
NODE_LEN_UM = 1.5     # [um] node of Ranvier length
AXON_TO_FIBER = 0.6   # axon diameter / fiber diameter
INL_PER_D = 100.0     # internodal length / fiber diameter

# A-beta fiber diameters: N(9, 1) um truncated to the 6-12 um literature range
D_MEAN, D_SD, D_MIN, D_MAX = 9.0, 1.0, 6.0, 12.0
N_FIBERS_REAL = 30_000  # dorsal column fibers the simulated sample stands for

# --- Geometry along the cord (z) -------------------------------------------
# The COMSOL model spans z = 0..10 mm with the stimulating contact at its
# centre. Fibers extend well past both ends so that neither sealed end sits
# near the stimulation site or the recording contacts.
Z_START = -20.0       # [mm] first node
Z_END_MIN = 72.0      # [mm] fibers reach at least this far
Z_STIM = 5.0          # [mm] stimulating contact
Z_REC = 40.0          # [mm] centre contact of the recording tripole
REC_SPACING = 4.0     # [mm] centre contact to each reference contact
SIGMA_E = 2e-4        # [S/mm] homogeneous conductivity used for recording
FEM_FIBERS_PER_SITE = 20  # with --field fem: 15 sites in the dorsal columns

# --- Stimulus and integration ----------------------------------------------
STIM_DELAY = 1.0      # [ms]
STIM_DUR = 0.1        # [ms] monophasic pulse width
DT = 0.001            # [ms] backward Euler; thresholds are within ~1 % of dt -> 0
REC_DT = 0.005        # [ms] sampling interval of the recordings
TSTOP = 6.0           # [ms] slowest fiber passes the recording site by ~3 ms
SPIKE_THRESHOLD = -20.0  # [mV] a fiber "fired" if it crosses this at Z_REC

# COMSOL line exports and the electrode-to-fiber distance of each line [mm].
# Distances follow the README (4.5/5/5.5 mm far, 3/3.5/4 mm near); the A/B/C
# order is inferred from the exported potentials, A being the largest.
SITES = {
    "far": [("FiberA_far.csv", 4.5), ("FiberB_far.csv", 5.0), ("fiberC_far.csv", 5.5)],
    "near": [("FiberA.csv", 3.0), ("FiberB.csv", 3.5), ("fiberC.csv", 4.0)],
}


COMSOL_DIR = HERE / "comsol"       # the COMSOL model and its line exports

MECHANISMS = ("sweeney", "axnode", "axnode_sensory", "axinter_sensory")


def load_mechanisms():
    """Make sure the compiled mechanisms are available: 'sweeney', 'axnode'
    for the MRG fiber and two more for its sensory variant (mrg/fiber.py)."""
    def available():
        try:
            probe = h.Section(name="probe")
            for name in MECHANISMS:
                probe.insert(name)
            return True
        except ValueError:
            return False

    if not available():          # not auto-loaded from the current directory
        neuron.load_mechanisms(str(HERE), warn_if_already_loaded=False)
    if not available():
        sys.exit(f"The mechanisms {', '.join(MECHANISMS)} are not all compiled. Run `nrnivmodl` in {HERE} first.")


def comsol_potential(csv_name, z_nodes_mm):
    """Potential at each node [mV per mA of stimulus] from a COMSOL line export.

    COMSOL exports arc length in metres and potential in volts for a 1 mA
    source. Outside the exported line the edge value is held: the export only
    covers the 10 mm FEM domain, and extrapolating its slope is not justified.
    """
    data = np.genfromtxt(COMSOL_DIR / csv_name, delimiter=",", comments="%")
    z_mm, v_mv = data[:, 0] * 1e3, data[:, 1] * 1e3
    return np.interp(z_nodes_mm, z_mm, v_mv)


def analytic_potential(dist_mm, z_nodes_mm):
    """Potential [mV per mA] of a point source in a homogeneous medium."""
    r = np.hypot(z_nodes_mm - Z_STIM, dist_mm)
    return 1.0 / (4 * np.pi * SIGMA_E * r)


def fem_potential(site, dcsf_mm, z_nodes_mm, contacts=None):
    """Potential [mV per mA] along one fiber site of the finite-element model,
    for a single contact at Z_STIM with a distant return. `contacts` gives
    another configuration as (offset along the lead [mm], fraction of the
    current) pairs."""
    from fem import fields
    options = {} if contacts is None else dict(contacts=contacts)
    return fields.load().potential(z_nodes_mm - Z_STIM, site, dcsf_mm, **options)


def fem_recording(site, dcsf_mm, contacts=None):
    """Tripolar recording through the finite-element model: the contact at
    Z_REC against the mean of its two neighbours on the lead (7 mm away).
    `contacts` gives another configuration as (offset [mm], weight) pairs.

    By reciprocity, the potential a node's membrane current produces at a
    contact equals that current times the potential the contact would produce
    at the node when carrying unit current. Returns a function of
    (node positions [mm], nodal currents [mA]) giving the recording [mV]."""
    from fem import fields
    field = fields.load()
    options = {} if contacts is None else dict(contacts=contacts)

    def record(z_mm, currents_ma):
        sensitivity = field.recording(z_mm - Z_REC, site, dcsf_mm, **options)
        return (currents_ma * sensitivity[:, None]).sum(axis=0)
    return record


class Fiber:
    """Myelinated fiber: active nodes joined by perfectly insulated internodes."""

    def __init__(self, index, diameter_um, z_start=Z_START, n_nodes=None, record=True):
        """By default the fiber spans Z_START..Z_END_MIN and records what the
        ECAP needs. Pass z_start/n_nodes for a custom span, record=False to
        skip the recordings (e.g. for threshold searches)."""
        self.diameter = diameter_um
        inl_um = INL_PER_D * diameter_um
        if n_nodes is None:
            n_nodes = int(np.ceil((Z_END_MIN - z_start) * 1e3 / inl_um)) + 1
        self.z = z_start + np.arange(n_nodes) * inl_um * 1e-3             # [mm]
        axon_diam = AXON_TO_FIBER * diameter_um
        self.node_area = np.pi * axon_diam * NODE_LEN_UM * 1e-8           # [cm2]

        self.nodes = []
        for i in range(n_nodes):
            node = h.Section(name=f"fiber[{index}].node[{i}]")
            node.nseg = 1
            node.diam = axon_diam
            node.L = NODE_LEN_UM
            # lump the internode's axial resistance into the node
            node.Ra = RHO_A * (NODE_LEN_UM + inl_um) / NODE_LEN_UM
            node.cm = C_M
            node.insert("sweeney")
            node.insert("extracellular")
            if i > 0:
                node.connect(self.nodes[-1](1))
            self.nodes.append(node)

        if record:
            self.i_mem = [h.Vector().record(n(0.5)._ref_i_membrane, REC_DT) for n in self.nodes]
            probe = self.nodes[int(np.argmin(np.abs(self.z - Z_REC)))]
            self.v_probe = h.Vector().record(probe(0.5)._ref_v, REC_DT)

    def set_field(self, phi_mv):
        for node, phi in zip(self.nodes, phi_mv):
            node(0.5).e_extracellular = phi

    def fired(self):
        return np.array(self.v_probe).max() > SPIKE_THRESHOLD

    def node_currents(self):
        """Membrane current of every node over time [mA], shape (nodes, samples)."""
        return np.array([np.array(v) for v in self.i_mem]) * self.node_area

    def recorded_potential(self, recording):
        """Single-fiber contribution to the tripolar recording [mV].

        `recording` is the fiber's distance from the electrode [mm] for the
        homogeneous-medium recording, or a function of (node positions,
        nodal currents) such as the one fem_recording returns."""
        if callable(recording):
            return recording(self.z, self.node_currents())
        return tripolar_potential(self.z, self.node_currents(), recording)


def tripolar_potential(z_mm, currents_ma, dist_mm):
    """Potential at a tripolar recording electrode [mV] from nodal currents.

    Each node is a point current source in a homogeneous medium (reciprocity).
    This ignores the tissue layers; fem_recording includes them.
    """
    def contact(z_contact):
        r = np.hypot(z_mm - z_contact, dist_mm)                           # [mm]
        return (currents_ma / (4 * np.pi * SIGMA_E * r[:, None])).sum(axis=0)

    references = contact(Z_REC - REC_SPACING) + contact(Z_REC + REC_SPACING)
    return contact(Z_REC) - 0.5 * references


def simulate_site(diameters, phi_fn, recording, amp_ma, fiber_model="sweeney"):
    """Stimulate every fiber at one location. Returns (t, summed ECAP [mV], n fired).

    `recording` is the electrode-to-fiber distance [mm] or a recording
    function; see Fiber.recorded_potential. `fiber_model` is "sweeney" (the
    Fiber class above), "mrg" or "mrg_sensory" (fiber_models.py). A fiber
    model whose thresholds are for the biphasic pulse gets that pulse: an
    equal phase of the opposite sign after surrogate.simulate.GAP_MS."""
    import fiber_models
    fiber_model = fiber_models.get(fiber_model)
    gap_ms = None
    if fiber_model.pulse == "biphasic":
        from surrogate import simulate
        gap_ms = simulate.GAP_MS
    fibers = [fiber_model.fiber(i, d) for i, d in enumerate(diameters)]
    fields = [phi_fn(f.z) * amp_ma for f in fibers]
    t_vec = h.Vector().record(h._ref_t, REC_DT)

    h.dt = fiber_model.dt
    fiber_model.initialize()
    h.continuerun(STIM_DELAY)
    for fiber, field in zip(fibers, fields):      # pulse on
        fiber.set_field(field)
    h.continuerun(STIM_DELAY + STIM_DUR)
    for fiber, field in zip(fibers, fields):      # pulse off
        fiber.set_field(np.zeros_like(field))
    if gap_ms is not None:                        # second phase
        h.continuerun(STIM_DELAY + STIM_DUR + gap_ms)
        for fiber, field in zip(fibers, fields):
            fiber.set_field(-field)
        h.continuerun(STIM_DELAY + 2 * STIM_DUR + gap_ms)
        for fiber, field in zip(fibers, fields):
            fiber.set_field(np.zeros_like(field))
    h.continuerun(TSTOP)

    ecap = sum(f.recorded_potential(recording) for f in fibers)
    n_fired = sum(f.fired() for f in fibers)
    return np.array(t_vec), ecap, n_fired


def ecap_amplitude(t, ecap):
    """N1-P2 amplitude: trough after the stimulus artifact to the following peak."""
    after = t > STIM_DELAY + STIM_DUR + 0.3
    t, ecap = t[after], ecap[after]
    i_n1 = int(np.argmin(ecap))
    return ecap[i_n1:].max() - ecap[i_n1]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--condition", choices=SITES, default="far",
                        help="posture: lead far from or near the fibers (default: far)")
    parser.add_argument("--field", choices=["comsol", "analytic", "fem"], default="comsol",
                        help="source of the extracellular potential (default: comsol)")
    parser.add_argument("--dcsf", type=float, metavar="MM",
                        help="with --field fem: dorsal CSF thickness, overriding --condition")
    parser.add_argument("--amp-ma", type=float, default=-6.0,
                        help="stimulus amplitude in mA, negative = cathodic (default: -6)")
    parser.add_argument("--n-per-site", type=int,
                        help="fibers simulated at each location (default: 100 at each of 3 "
                             "distances; 20 at each of the 15 finite-element sites)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--save", metavar="PNG", help="save the plot instead of showing it")
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()

    load_mechanisms()
    rng = np.random.default_rng(args.seed)
    diameter_dist = truncnorm((D_MIN - D_MEAN) / D_SD, (D_MAX - D_MEAN) / D_SD,
                              loc=D_MEAN, scale=D_SD)

    # one entry per fiber location: (label, potential along the fiber, recording)
    if args.field == "fem":
        from fem import fields
        field = fields.load()
        dcsf = args.dcsf if args.dcsf is not None else fields.POSTURE_DCSF[args.condition]
        locations = [(f"{field.site_x[i]:.1f} mm off the midline, {field.site_depth[i]:.1f} mm deep",
                      lambda z, i=i: fem_potential(i, dcsf, z), fem_recording(i, dcsf))
                     for i in range(field.n_sites)]
        description = f"finite-element field, {dcsf:g} mm of dorsal CSF"
    else:
        locations = [(f"{dist_mm:.1f} mm",
                      (lambda z, name=csv_name: comsol_potential(name, z)) if args.field == "comsol"
                      else (lambda z, d=dist_mm: analytic_potential(d, z)), dist_mm)
                     for csv_name, dist_mm in SITES[args.condition]]
        description = f"{args.condition} / {args.field} field"
    n_per_site = args.n_per_site or (FEM_FIBERS_PER_SITE if args.field == "fem" else 100)

    total, n_fired, n_sim = 0.0, 0, 0
    for label, phi_fn, recording in locations:
        diameters = diameter_dist.rvs(n_per_site, random_state=rng)
        t, ecap, fired = simulate_site(diameters, phi_fn, recording, args.amp_ma)
        print(f"  {label}: {fired}/{len(diameters)} fibers fired")
        total, n_fired, n_sim = total + ecap, n_fired + fired, n_sim + len(diameters)

    # scale the simulated sample up to the full population, mV -> uV
    ecap_uv = total * (N_FIBERS_REAL / n_sim) * 1e3
    amplitude = ecap_amplitude(t, ecap_uv)
    print(f"{description} / {args.amp_ma:g} mA: "
          f"{n_fired}/{n_sim} fibers fired, ECAP N1-P2 = {amplitude:.2f} uV")
    if n_fired == 0:
        print("No fiber fired: the trace is stimulus artifact only, not an ECAP.")

    if not args.no_plot:
        import matplotlib
        if args.save:
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.plot(t, ecap_uv)
        plt.xlabel("Time (ms)")
        plt.ylabel("Recorded potential (µV)")
        plt.title(f"ECAP, {args.condition} condition ({n_fired}/{n_sim} fibers fired)")
        plt.tight_layout()
        if args.save:
            plt.savefig(args.save, dpi=150)
        else:
            plt.show()


if __name__ == "__main__":
    main()
