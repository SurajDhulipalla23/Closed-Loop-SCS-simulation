"""The solved finite-element fields, for the fiber model and the simulators.

Needs only numpy and scipy: the fields are solved once by fem/build.py and
stored in fem/data/fields.npz.

Because the cross-section is the same at every level, the field of a contact
at z0 is the stored field shifted by z0. Any electrode configuration on the
lead, and the sensitivity of any recording configuration, is therefore a
weighted sum of shifted copies of one solution.
"""
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

DATA_PATH = Path(__file__).parent / "data" / "fields.npz"
CONTACT_PITCH = 7.0                      # [mm] centre to centre
POSTURE_DCSF = {"far": 4.4, "near": 2.0}  # dorsal CSF thickness [mm], as modelled in Brucker-Hahn et al. 2023
MONOPOLAR = ((0.0, 1.0),)
TRIPOLAR_RECORDING = ((0.0, 1.0), (-CONTACT_PITCH, -0.5), (CONTACT_PITCH, -0.5))


class FemField:
    """Potential along each fiber site as a function of posture."""

    def __init__(self, path=DATA_PATH):
        data = np.load(path)
        self.dcsf = data["dcsf_mm"]
        self.z = data["z_mm"]
        self.site_x, self.site_depth = data["site_x_mm"], data["site_depth_mm"]
        self.site_distance = data["site_distance_mm"]          # (postures, sites), from the lead axis
        self.n_sites = len(self.site_x)
        self.cell = data["cell"] if "cell" in data.files else None     # dense sites: the coarse site each belongs to
        self._data = data["potential_mv_per_ma"]                       # (postures, sites, z)
        self._splines = {}

    def _between(self, site, j):
        """Spline along z of one site at solved postures j and j + 1."""
        key = (int(site), j)
        if key not in self._splines:
            self._splines[key] = CubicSpline(self.z, self._data[j:j + 2, site], axis=1)
        return self._splines[key]

    def _posture(self, dcsf):
        if not self.dcsf[0] <= dcsf <= self.dcsf[-1]:
            raise ValueError(f"dorsal CSF thickness must be between {self.dcsf[0]} and {self.dcsf[-1]} mm, got {dcsf}")
        j = min(int(np.searchsorted(self.dcsf, dcsf, side="right")) - 1, len(self.dcsf) - 2)
        return j, (dcsf - self.dcsf[j]) / (self.dcsf[j + 1] - self.dcsf[j])

    def potential(self, z_mm, site, dcsf, contacts=MONOPOLAR):
        """Potential [mV per mA] at positions z_mm along one fiber site.

        z_mm is measured from the reference contact. `contacts` lists
        (offset along the lead [mm], fraction of the current); the default is
        one contact carrying +1 mA with the return far away. Between solved
        postures the field is interpolated linearly."""
        z_mm = np.asarray(z_mm, float)
        j, f = self._posture(dcsf)
        total = np.zeros_like(z_mm)
        for offset, weight in contacts:
            at = np.clip(z_mm - offset, self.z[0], self.z[-1])
            low, high = self._between(site, j)(at)
            total += weight * ((1 - f) * low + f * high)
        return total

    def recording(self, z_mm, site, dcsf, contacts=TRIPOLAR_RECORDING):
        """Recording sensitivity [mV per mA of membrane current] at positions
        z_mm measured from the centre recording contact (reciprocity)."""
        return self.potential(z_mm, site, dcsf, contacts)

    def distance(self, site, dcsf):
        """Distance of a site from the lead axis [mm] in this posture."""
        j, f = self._posture(dcsf)
        return (1 - f) * self.site_distance[j, site] + f * self.site_distance[j + 1, site]


DORSAL_HALF_PATH = Path(__file__).parent / "data" / "fields_dorsal_half.npz"
DENSE_PATH = Path(__file__).parent / "data" / "fields_dense.npz"


@lru_cache(maxsize=4)
def load(path=DATA_PATH):
    """The block of sites in the dorsal columns by default; DORSAL_HALF_PATH
    has sites across the dorsal half of the cord."""
    return FemField(path)
