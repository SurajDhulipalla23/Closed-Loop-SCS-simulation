"""The fiber population placed in the finite-element model.

Same fibers as the rest of the repository (diameters N(9, 1) um truncated to
6-12 um), spread evenly over the fiber sites in the dorsal columns instead of
three distances from a point source.
"""
import numpy as np
from scipy.stats import truncnorm

from surrogate import fields as windows

D_MEAN, D_SD, D_MIN, D_MAX = 9.0, 1.0, 6.0, 12.0
Z_FIRST_NODE_TO_ELECTRODE = -25.0    # [mm] nerve_3D: Z_START - Z_STIM
N_PER_SITE = 20
PW_MS = 0.1


def fibers(n_sites, n_per_site=N_PER_SITE, seed=0):
    """Diameter [um], node-grid offset and site index of every fiber."""
    rng = np.random.default_rng(seed)
    dist = truncnorm((D_MIN - D_MEAN) / D_SD, (D_MAX - D_MEAN) / D_SD, loc=D_MEAN, scale=D_SD)
    d_um = dist.rvs(n_sites * n_per_site, random_state=rng)
    # place the node grid where nerve_3D places it relative to the electrode
    offset = (Z_FIRST_NODE_TO_ELECTRODE / (windows.INL_PER_D * d_um * 1e-3)) % 1.0
    offset -= offset >= 0.5
    return d_um, offset, np.repeat(np.arange(n_sites), n_per_site)


def stimulus(field, d_um, offset, site, dcsf, contacts=None):
    """Potential at the nodes of each fiber's window [mV per mA] for a
    cathodic pulse, shape (fibers, nodes)."""
    kwargs = {} if contacts is None else dict(contacts=contacts)
    return np.stack([-field.potential(windows.node_positions(d, off), s, dcsf, **kwargs)
                     for d, off, s in zip(d_um, offset, site)])


def cases(field, dcsf, n_per_site=N_PER_SITE, seed=0, pw_ms=PW_MS):
    """One dictionary per fiber, in the form surrogate.simulate.solve_cases takes."""
    d_um, offset, site = fibers(field.n_sites, n_per_site, seed)
    phi = stimulus(field, d_um, offset, site, dcsf)
    return [dict(d_um=d, offset=o, site=int(s), pw_ms=pw_ms, phi=p, dcsf=dcsf)
            for d, o, s, p in zip(d_um, offset, site, phi)]
