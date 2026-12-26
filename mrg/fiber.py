"""The MRG myelinated fiber: a double-cable model with explicit myelin.

McIntyre CC, Richardson AG, Grill WM (2002), J Neurophysiol 87:995-1006.

Each internode is ten compartments: the myelin attachment (MYSA), the
paranode main segment (FLUT) and six internodal segments (STIN), mirrored
about the middle. The axon and the myelin are separate conductors with a thin
periaxonal space between them, so current can leave the axon under the myelin
and travel along that space. The node carries fast and persistent sodium,
slow potassium and a leak (axnode.mod).

The model was published for nine fiber diameters. Here the geometry is
interpolated linearly between them, so any diameter from 5.7 to 16 um can be
built.

`Fiber` has the interface of nerve_3D.Fiber, with one difference: `z` lists
every compartment, not just the nodes, because every compartment sees the
field and contributes current to a recording.

variant="sensory" builds the sensory axon of Gaines et al. (2018), J Comput
Neurosci 45:29-43, on the same geometry: a node with shifted sodium
kinetics, half the slow potassium and an added fast potassium current
(axnode_sensory.mod), and active membrane under the myelin (slow and fast
potassium and Ih, axinter_sensory.mod) where the MRG fiber is passive. The
published models of dorsal column stimulation that this repository is
compared with build on that axon.
"""
import numpy as np

# Published geometry [um] by fiber diameter: axon diameter, node diameter,
# MYSA diameter, FLUT diameter, node-to-node distance, FLUT length, number of
# myelin lamellae.
DIAMETERS = np.array([5.7, 7.3, 8.7, 10.0, 11.5, 12.8, 14.0, 15.0, 16.0])
TABLE = dict(
    axon_d=np.array([3.4, 4.6, 5.8, 6.9, 8.1, 9.2, 10.4, 11.5, 12.7]),
    node_d=np.array([1.9, 2.4, 2.8, 3.3, 3.7, 4.2, 4.7, 5.0, 5.5]),
    mysa_d=np.array([1.9, 2.4, 2.8, 3.3, 3.7, 4.2, 4.7, 5.0, 5.5]),
    flut_d=np.array([3.4, 4.6, 5.8, 6.9, 8.1, 9.2, 10.4, 11.5, 12.7]),
    internode=np.array([500.0, 750.0, 1000.0, 1150.0, 1250.0, 1350.0, 1400.0, 1450.0, 1500.0]),
    flut_len=np.array([35.0, 38.0, 40.0, 46.0, 50.0, 54.0, 56.0, 58.0, 60.0]),
    lamellae=np.array([80.0, 100.0, 110.0, 120.0, 130.0, 135.0, 140.0, 145.0, 150.0]),
)
NODE_LEN, MYSA_LEN = 1.0, 3.0          # [um]
STIN_PER_INTERNODE = 6
PER_INTERNODE = 1 + 2 + 2 + STIN_PER_INTERNODE       # compartments from one node to the next
RHO_A = 70.0                           # [ohm*cm] axoplasm and periaxonal fluid
C_M = 2.0                              # [uF/cm2] axolemma
MYELIN_C, MYELIN_G = 0.1, 0.001        # [uF/cm2], [S/cm2] per lamella membrane
GAP_MYSA, GAP_FLUT, GAP_STIN = 0.002, 0.004, 0.004   # [um] width of the periaxonal space
G_MYSA, G_INTERNODE = 0.001, 0.0001    # [S/cm2] passive axolemma under the myelin
V_REST = -80.0                         # [mV]
CELSIUS = 37.0
DT = 0.0025                            # [ms] backward Euler: thresholds within 1% of dt -> 0 (mrg/validate.py)
SPIKE_THRESHOLD = -20.0                # [mV]

# Sensory variant (Gaines et al. 2018). Conductances under the myelin [S/cm2]
# are per area of a section with the fiber's diameter, as published:
# slow potassium, fast potassium, Ih, leak.
SENSORY_V_REST = -79.3565              # [mV]
SETTLE_MS, SETTLE_DT = 500.0, 5.0      # [ms] run to rest before a stimulus
SENSORY_INTERNODE = {
    "mysa": dict(gkbar=0.001324, gkf=0.1642, gq=0.003102, gl=0.001716),
    "flut": dict(gkbar=0.001324, gkf=0.02737, gq=0.003102, gl=0.0001716),
    "stin": dict(gkbar=0.001324, gkf=0.02737, gq=0.003102, gl=0.0001716),
}


def geometry(d_um):
    """Geometry of a fiber of this diameter [um], interpolated from the table."""
    if not DIAMETERS[0] <= d_um <= DIAMETERS[-1]:
        raise ValueError(f"the MRG model covers fiber diameters {DIAMETERS[0]} to {DIAMETERS[-1]} um, got {d_um}")
    g = {name: float(np.interp(d_um, DIAMETERS, column)) for name, column in TABLE.items()}
    g["stin_len"] = (g["internode"] - NODE_LEN - 2 * MYSA_LEN - 2 * g["flut_len"]) / STIN_PER_INTERNODE
    return g


def settle(h, sensory=False):
    """Put every fiber in NEURON at rest, at t = 0. The MRG fiber rests at
    one potential. The sensory variant does not: Ih holds the membrane under
    the myelin about 2 mV above the nodes, so it is run to its steady state
    first, in steps too long for anything but the slow gates to matter. The
    nodes then sit within 0.002 mV of the published -79.3565 mV."""
    h.finitialize(SENSORY_V_REST if sensory else V_REST)
    if sensory:
        dt = h.dt
        h.t, h.dt = -SETTLE_MS, SETTLE_DT
        while h.t < -SETTLE_DT / 2:
            h.fadvance()
        h.dt, h.t = dt, 0.0
        h.fcurrent()
        h.frecord_init()


def internode_mm(d_um):
    """Node-to-node distance [mm]."""
    return np.interp(d_um, DIAMETERS, TABLE["internode"]) * 1e-3


def compartments(d_um):
    """The compartments from one node up to the next: (kind, length [um],
    centre [um] measured from the centre of the node)."""
    g = geometry(d_um)
    half = [("node", NODE_LEN), ("mysa", MYSA_LEN), ("flut", g["flut_len"])] + [("stin", g["stin_len"])] * 3
    order = half + half[:0:-1]                           # mirrored; the next node is not included
    lengths = np.array([length for _, length in order])
    centres = np.cumsum(lengths) - lengths / 2 - NODE_LEN / 2
    return [kind for kind, _ in order], lengths, centres


def compartment_positions(d_um, node_z_mm):
    """z [mm] of every compartment of a fiber whose nodes are at node_z_mm
    (evenly spaced by internode_mm): PER_INTERNODE per internode, then the
    last node."""
    _, _, centres = compartments(d_um)
    node_z_mm = np.asarray(node_z_mm, float)
    z = node_z_mm[:-1, None] + centres[None, :] * 1e-3
    return np.concatenate([z.ravel(), node_z_mm[-1:]])


def _periaxonal_resistance(inner_d, gap):
    """Resistance per length of the periaxonal space [megohm/cm]."""
    return RHO_A * 100 / (np.pi * ((inner_d / 2 + gap) ** 2 - (inner_d / 2) ** 2))


class Fiber:
    """One MRG fiber as a chain of single-compartment NEURON sections."""

    def __init__(self, index, diameter_um, z_start=None, n_nodes=None, record=True, record_span=None,
                 variant="motor"):
        """By default the fiber spans nerve_3D's Z_START..Z_END_MIN. With
        record=True the membrane and periaxonal potentials of every
        compartment are recorded, which an ECAP needs; `record_span`
        (z_low, z_high) [mm] limits that to part of the fiber."""
        import nerve_3D as layout
        from neuron import h
        self.h, self.diameter, self.variant = h, diameter_um, variant
        sensory = variant == "sensory"
        self.v_rest = SENSORY_V_REST if sensory else V_REST
        g = geometry(diameter_um)
        z_start = layout.Z_START if z_start is None else z_start
        inl_mm = g["internode"] * 1e-3
        if n_nodes is None:
            n_nodes = int(np.ceil((layout.Z_END_MIN - z_start) / inl_mm)) + 1
        self.node_z = z_start + np.arange(n_nodes) * inl_mm
        self.z = compartment_positions(diameter_um, self.node_z)
        kinds, lengths, _ = compartments(diameter_um)
        kinds = kinds * (n_nodes - 1) + ["node"]
        lengths = np.concatenate([np.tile(lengths, n_nodes - 1), [NODE_LEN]])
        self.is_node = np.array([kind == "node" for kind in kinds])

        d = diameter_um
        myelin_g, myelin_c = MYELIN_G / (2 * g["lamellae"]), MYELIN_C / (2 * g["lamellae"])
        # kind -> (section diameter, axon diameter inside it, periaxonal gap, axolemma conductance)
        spec = {
            "node": (g["node_d"], g["node_d"], GAP_MYSA, None),
            "mysa": (d, g["mysa_d"], GAP_MYSA, G_MYSA),
            "flut": (d, g["flut_d"], GAP_FLUT, G_INTERNODE),
            "stin": (d, g["axon_d"], GAP_STIN, G_INTERNODE),
        }
        self.sections, self.nodes = [], []
        for i, (kind, length) in enumerate(zip(kinds, lengths)):
            diam, inner, gap, g_pas = spec[kind]
            sec = h.Section(name=f"mrg[{index}].{kind}[{i}]")
            sec.nseg, sec.diam, sec.L = 1, diam, length
            # the section has the fiber's diameter; Ra and cm are rescaled so
            # that it behaves as an axon of diameter `inner`
            sec.Ra = RHO_A * (diam / inner) ** 2
            sec.cm = C_M * inner / diam
            sec.insert("extracellular")
            seg = sec(0.5)
            seg.xraxial[0] = _periaxonal_resistance(inner, gap)
            if kind == "node":
                sec.insert("axnode_sensory" if sensory else "axnode")
                seg.xg[0], seg.xc[0] = 1e10, 0.0          # no myelin over the node
                self.nodes.append(sec)
            else:
                if sensory:
                    sec.insert("axinter_sensory")
                    for name, value in SENSORY_INTERNODE[kind].items():
                        setattr(seg.axinter_sensory, name, value)
                else:
                    sec.insert("pas")
                    seg.pas.g, seg.pas.e = g_pas * inner / diam, V_REST
                seg.xg[0], seg.xc[0] = myelin_g, myelin_c
            if self.sections:
                sec.connect(self.sections[-1](1))
            self.sections.append(sec)

        # resistance between neighbouring compartment centres [megohm], inside
        # the axon and along the periaxonal space
        area = np.pi * np.array([s.diam for s in self.sections]) ** 2 / 4
        axial = 1e-2 * np.array([s.Ra for s in self.sections]) * (lengths / 2) / area
        peri = 1e-4 * np.array([s(0.5).xraxial[0] for s in self.sections]) * (lengths / 2)
        self._r_axial = axial[:-1] + axial[1:]
        self._r_peri = peri[:-1] + peri[1:]

        self._recorded = None
        if record:
            low, high = (-np.inf, np.inf) if record_span is None else record_span
            inside = np.flatnonzero((self.z >= low) & (self.z <= high))
            first, last = max(inside[0] - 1, 0), min(inside[-1] + 1, len(self.z) - 1)
            self._recorded = np.arange(first, last + 1)
            self._v = [h.Vector().record(self.sections[i](0.5)._ref_v, layout.REC_DT) for i in self._recorded]
            self._vext = [h.Vector().record(self.sections[i](0.5)._ref_vext[0], layout.REC_DT)
                          for i in self._recorded]
            probe = self.nodes[int(np.argmin(np.abs(self.node_z - layout.Z_REC)))]
            self.v_probe = h.Vector().record(probe(0.5)._ref_v, layout.REC_DT)

    def initialize(self):
        """Start the fiber (and every other fiber in NEURON) at rest."""
        settle(self.h, self.variant == "sensory")

    def set_field(self, phi_mv):
        """Extracellular potential [mV] at every compartment (self.z)."""
        for sec, phi in zip(self.sections, phi_mv):
            sec(0.5).e_extracellular = phi

    def set_node_field(self, phi_mv):
        """Extracellular potential given at the nodes only (self.node_z); the
        compartments between them get a cubic interpolation."""
        from scipy.interpolate import CubicSpline
        self.set_field(CubicSpline(self.node_z, phi_mv)(self.z))

    def fired(self):
        return np.array(self.v_probe).max() > SPIKE_THRESHOLD

    def node_currents(self):
        """Current each compartment passes to the surrounding tissue over
        time [mA], shape (compartments, samples); zero outside the recorded
        span. Positions are self.z.

        This is the current that crosses the myelin (or the nodal gap), which
        is what a distant electrode sees. It is found from charge
        conservation: what flows into a compartment along the axon and along
        the periaxonal space, minus what flows on, must leave sideways."""
        peri = np.array([np.array(v) for v in self._vext])           # periaxonal potential
        inside = np.array([np.array(v) for v in self._v]) + peri     # potential inside the axon
        k = self._recorded[:-1]
        along = (np.diff(inside, axis=0) / self._r_axial[k, None]
                 + np.diff(peri, axis=0) / self._r_peri[k, None])    # [nA], minus the current k -> k+1
        out = np.zeros((len(self.z), inside.shape[1]))
        first, last = self._recorded[0], self._recorded[-1]
        if first == 0:
            out[0] = along[0]
        if last == len(self.z) - 1:
            out[-1] = -along[-1]
        out[first + 1:last] = np.diff(along, axis=0)
        return out * 1e-6

    def recorded_potential(self, recording):
        return recording(self.z, self.node_currents())
