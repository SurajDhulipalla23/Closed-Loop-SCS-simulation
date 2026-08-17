"""Physics checks behind the surrogate's input representation.

Run from the repository root after `nrnivmodl`:  pytest
"""
import numpy as np
import pytest

from surrogate import fields

DT = 0.005   # coarser than the dataset's step: these tests compare like with like


@pytest.fixture(scope="module")
def simulate():
    import nerve_3D
    from surrogate import simulate
    nerve_3D.load_mechanisms()
    return simulate


def monopolar(d_um, r_mm, sign=-1.0):
    return fields.point_source_field(fields.node_positions(d_um), fields.sources_for("monopolar", r_mm, sign=sign))


def test_normalize_separates_shape_and_scale():
    drive = fields.drive(np.stack([monopolar(9.0, 3.0), 4.0 * monopolar(9.0, 3.0)]))
    shape, scale = fields.normalize(drive)
    assert np.allclose(shape[0], shape[1])
    assert np.isclose(scale[1], 4.0 * scale[0])
    assert np.isclose(np.abs(shape).max(), 1.0)


def test_threshold_depends_on_node_potentials_not_diameter(simulate):
    phi = monopolar(9.0, 3.0)
    thresholds = [simulate.threshold(d, 0.0, phi, 0.1, dt=DT) for d in (6.0, 9.0, 16.0)]
    assert np.allclose(thresholds, thresholds[0], rtol=0.005)   # bisection resolution


def test_threshold_scales_inversely_with_field(simulate):
    phi = monopolar(9.0, 3.0)
    base = simulate.threshold(9.0, 0.0, phi, 0.1, dt=DT)
    scaled = simulate.threshold(9.0, 0.0, 3.0 * phi, 0.1, dt=DT)
    assert scaled == pytest.approx(base / 3.0, rel=0.01)   # bisection resolution


def test_cathodic_threshold_is_lower_than_anodic(simulate):
    cathodic = simulate.threshold(9.0, 0.0, monopolar(9.0, 3.0, -1.0), 0.1, dt=DT)
    anodic = simulate.threshold(9.0, 0.0, monopolar(9.0, 3.0, +1.0), 0.1, dt=DT)
    assert 2.0 < anodic / cathodic < 8.0


def test_threshold_rises_with_distance_and_falls_with_pulse_width(simulate):
    near = simulate.threshold(9.0, 0.0, monopolar(9.0, 2.0), 0.1, dt=DT)
    far = simulate.threshold(9.0, 0.0, monopolar(9.0, 5.0), 0.1, dt=DT)
    long_pulse = simulate.threshold(9.0, 0.0, monopolar(9.0, 5.0), 0.4, dt=DT)
    assert near < far
    assert long_pulse < far
