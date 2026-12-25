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


def stimulus(field, d_um, offset, site, dcsf, contacts=None, model="sweeney"):
    """Potential at the nodes of each fiber's window [mV per mA] for a
    cathodic pulse, shape (fibers, nodes)."""
    import fiber_models
    kwargs = {} if contacts is None else dict(contacts=contacts)
    nodes = fiber_models.get(model).node_positions
    return np.stack([-field.potential(nodes(d, off), s, dcsf, **kwargs) for d, off, s in zip(d_um, offset, site)])


def cases(field, dcsf, n_per_site=N_PER_SITE, seed=0, pw_ms=PW_MS):
    """One dictionary per fiber, in the form surrogate.simulate.solve_cases takes."""
    d_um, offset, site = fibers(field.n_sites, n_per_site, seed)
    phi = stimulus(field, d_um, offset, site, dcsf)
    return [dict(d_um=d, offset=o, site=int(s), pw_ms=pw_ms, phi=p, dcsf=dcsf)
            for d, o, s, p in zip(d_um, offset, site, phi)]


# --- one simulated population for many assumed ones ---------------------------
# The published model (Brucker-Hahn et al. 2023) spreads its fibers over the
# dorsal half of the cord, with diameters from 6 to 15.9 um weighted by their
# measured densities. superset() covers that whole range evenly; weights()
# then turns it into any narrower population by counting each fiber more or
# less, so no population needs its own NEURON runs.

SUPERSET_D_UM = (6.0, 15.9)
SUPERSET_PER_SITE = 30


def superset(n_sites, n_per_site=SUPERSET_PER_SITE, d_range=SUPERSET_D_UM, seed=0, model="sweeney"):
    """Diameters spread evenly over d_range at every site (one draw from each
    of n_per_site equal bins), with the node offset a full-length fiber of
    this fiber model has."""
    import fiber_models
    rng = np.random.default_rng(seed)
    low, high = d_range
    bins = (np.arange(n_per_site)[None, :] + rng.random((n_sites, n_per_site))) / n_per_site
    d_um = (low + bins * (high - low)).ravel()
    offset = np.array([fiber_models.get(model).node_offset(d) for d in d_um])
    return d_um, offset, np.repeat(np.arange(n_sites), n_per_site)


def normal_density(d_um, mean=D_MEAN, sd=D_SD, low=D_MIN, high=D_MAX):
    """The repository's original diameter distribution: N(9, 1) um cut to 6-12 um."""
    d_um = np.asarray(d_um, float)
    return np.exp(-0.5 * ((d_um - mean) / sd) ** 2) * ((d_um >= low) & (d_um <= high))


def falling_density(d_um, scale_um):
    """Fiber density falling by a factor e every scale_um of diameter. Large
    fibers are rarer than small ones in the human dorsal columns; how steeply
    is a free parameter here. scale_um = inf gives equal numbers."""
    d_um = np.asarray(d_um, float)
    return np.ones_like(d_um) if np.isinf(scale_um) else np.exp(-(d_um - SUPERSET_D_UM[0]) / scale_um)


def weights(site_x, site_depth, site, d_um, half_width=np.inf, depth=np.inf, density=None):
    """How much each fiber of superset() counts in an assumed population:
    sites within half_width of the midline and depth of the cord surface
    [mm], with fiber numbers following density(d_um)."""
    inside = (site_x[site] <= half_width + 1e-9) & (site_depth[site] <= depth + 1e-9)
    return inside * (1.0 if density is None else density(d_um))
