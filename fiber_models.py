"""The two myelinated-fiber models, behind one interface.

"sweeney": nodes with the Sweeney (1987) membrane joined by perfectly
insulating internodes (nerve_3D.Fiber). The repository's original model.

"mrg": the McIntyre-Richardson-Grill (2002) double-cable fiber with explicit
myelin and paranodes (mrg/fiber.py).

Nothing here imports NEURON until a fiber is built.
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
N_NODES = 51                               # nodes in the window a threshold is computed on
Z_FIRST_NODE_TO_ELECTRODE = -25.0          # [mm] nerve_3D: Z_START - Z_STIM


@dataclass(frozen=True)
class FiberModel:
    name: str
    dt: float                              # [ms] time step of every run with this model
    surrogate_path: Path                   # trained threshold ensemble for finite-element fields
    d_range: tuple                         # fiber diameters the model can build [um]

    def internode_mm(self, d_um):
        """Node-to-node distance [mm]."""
        if self.name == "mrg":
            from mrg import fiber
            return fiber.internode_mm(d_um)
        return 0.1 * np.asarray(d_um, float)

    def node_positions(self, d_um, offset_frac=0.0):
        """z of each node of the threshold window [mm]. offset_frac in
        [-0.5, 0.5) shifts the node grid relative to the electrode by that
        fraction of one internode."""
        return (np.arange(N_NODES) - N_NODES // 2 + offset_frac) * self.internode_mm(d_um)

    def node_offset(self, d_um):
        """The offset_frac that puts the node grid where a full-length fiber
        (first node at nerve_3D.Z_START) has it relative to the electrode."""
        offset = (Z_FIRST_NODE_TO_ELECTRODE / self.internode_mm(d_um)) % 1.0
        return offset - (offset >= 0.5)

    def fiber(self, index, d_um, **options):
        """A NEURON fiber. Options as nerve_3D.Fiber: z_start, n_nodes, record."""
        import nerve_3D
        from neuron import h
        if self.name == "mrg":
            from mrg import fiber
            h.celsius = fiber.CELSIUS
            return fiber.Fiber(index, d_um, **options)
        return nerve_3D.Fiber(index, d_um, **options)


MODELS = {
    "sweeney": FiberModel("sweeney", 0.001, HERE / "fem" / "results" / "model.pt", (2.0, 20.0)),
    "mrg": FiberModel("mrg", 0.0025, HERE / "mrg" / "results" / "model.pt", (5.7, 16.0)),
}


def get(model):
    return model if isinstance(model, FiberModel) else MODELS[model]


def set_node_field(fiber, phi_mv):
    """Apply a field given at the fiber's nodes [mV]."""
    getattr(fiber, "set_node_field", fiber.set_field)(phi_mv)
