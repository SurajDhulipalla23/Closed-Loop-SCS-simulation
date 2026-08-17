"""Extracellular field families and the surrogate's input representation.

Pure numpy: importable without NEURON or PyTorch.

Every field is the potential at the nodes of one fiber for 1 mA of stimulus
[mV per mA], produced by point sources in a homogeneous medium. The fiber is a
window of N_NODES nodes centred near z = 0.
"""
import numpy as np

N_NODES = 51
SIGMA = 2e-4          # [S/mm] medium conductivity (matches nerve_3D.SIGMA_E)
INL_PER_D = 100.0     # internodal length / fiber diameter
PW_STEP = 0.005       # [ms] pulse widths are multiples of this

# Parameter ranges. "id" is what the surrogate is trained on; the others are
# held out entirely and probe one kind of shift each.
SPLITS = {
    "id":           dict(families=("monopolar", "bipolar"), d_um=(6, 12),  r_mm=(1, 6)),
    "ood_tripolar": dict(families=("tripolar",),            d_um=(6, 12),  r_mm=(1, 6)),
    "ood_far":      dict(families=("monopolar", "bipolar"), d_um=(6, 12),  r_mm=(12, 16)),
    "ood_diameter": dict(families=("monopolar", "bipolar"), d_um=(12, 16), r_mm=(1, 6)),
}
PW_MS = (0.05, 0.5)          # pulse width, log-uniform
SEPARATION_MM = (3, 12)      # contact spacing for multi-contact configurations


def node_positions(d_um, offset_frac=0.0):
    """z of each node [mm]. offset_frac in [-0.5, 0.5) shifts the node grid
    relative to the electrode by that fraction of one internode."""
    inl_mm = INL_PER_D * d_um * 1e-3
    return (np.arange(N_NODES) - N_NODES // 2 + offset_frac) * inl_mm


def point_source_field(z_mm, sources):
    """Potential [mV per mA] from point sources given as (z0_mm, r_mm, weight)."""
    phi = np.zeros_like(z_mm, dtype=float)
    for z0, r, weight in sources:
        phi += weight / (4 * np.pi * SIGMA * np.hypot(z_mm - z0, r))
    return phi


def sources_for(family, r_mm, sep_mm=0.0, sign=-1.0):
    """Electrode configuration as point sources. Weights are fractions of the
    stimulus current; negative = cathode."""
    if family == "monopolar":
        return [(0.0, r_mm, sign)]
    if family == "bipolar":
        return [(0.0, r_mm, -1.0), (sep_mm, r_mm, 1.0)]
    if family == "tripolar":   # guarded cathode
        return [(0.0, r_mm, -1.0), (-sep_mm, r_mm, 0.5), (sep_mm, r_mm, 0.5)]
    raise ValueError(family)


def sample_case(rng, split):
    """Draw one (fiber, pulse, electrode configuration) case from a split."""
    spec = SPLITS[split]
    family = spec["families"][rng.integers(len(spec["families"]))]
    d_um = rng.uniform(*spec["d_um"])
    r_mm = np.exp(rng.uniform(*np.log(spec["r_mm"])))
    pw_ms = np.exp(rng.uniform(*np.log(PW_MS)))
    pw_ms = max(PW_STEP, round(pw_ms / PW_STEP) * PW_STEP)
    sep_mm = rng.uniform(*SEPARATION_MM) if family != "monopolar" else 0.0
    sign = -1.0 if rng.random() < 0.7 else 1.0     # monopolar: 70% cathodic
    offset = rng.uniform(-0.5, 0.5)
    phi = point_source_field(node_positions(d_um, offset), sources_for(family, r_mm, sep_mm, sign))
    return dict(family=family, d_um=d_um, r_mm=r_mm, pw_ms=pw_ms, sep_mm=sep_mm,
                sign=sign if family == "monopolar" else -1.0, offset=offset, phi=phi)


def drive(phi):
    """Extracellular drive on each node [mV per mA]: the second difference of
    the potential (first difference at the two sealed ends).

    This is the only way the field enters the cable equation, and in this
    fiber model the node-to-node coupling does not depend on diameter, so the
    drive sequence plus the pulse width fully determines the threshold.
    Positive values depolarize.
    """
    phi = np.atleast_2d(phi)
    out = np.empty_like(phi, dtype=float)
    out[:, 1:-1] = phi[:, :-2] - 2 * phi[:, 1:-1] + phi[:, 2:]
    out[:, 0] = phi[:, 1] - phi[:, 0]
    out[:, -1] = phi[:, -2] - phi[:, -1]
    return out


def normalize(drive_mv):
    """Split the drive into shape (max |value| = 1) and scale [mV per mA].

    Scaling a field by k divides its threshold by k, so threshold * scale
    depends on the shape alone. The surrogate predicts that product.
    """
    scale = np.abs(drive_mv).max(axis=1)
    return drive_mv / scale[:, None], scale
