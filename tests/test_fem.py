"""Checks for the finite-element field model.

The solver is tested against exact solutions on a plain block of tissue (no
gmsh needed), the stored fields for what physics requires of them, and the
spinal-canal geometry where gmsh is available.
"""
import numpy as np
import pytest

from fem import fields, geometry, population, solve

pytest.importorskip("skfem")
pytest.importorskip("pyamg")

WHITE_ACROSS, WHITE_ALONG = 0.083e-3, 0.6e-3      # [S/mm]
CSF = 1.7e-3


# --- the solver against exact solutions --------------------------------------

def solve_block(step, sigma_of, exact, source_y=0.0, half_width=8.0):
    """A point source in a block whose boundary is held at the exact solution.
    Returns the relative error at every node 3 to 6 mm from the source."""
    xy, triangles, ticks = solve.grid_mesh(half_width, step)
    ground, _ = solve.boundary_nodes(xy, triangles, len(ticks))
    n = len(xy)
    points = np.stack([np.tile(xy[:, 0], len(ticks)), np.tile(xy[:, 1], len(ticks)), np.repeat(ticks, n)])
    block = solve.Conductor(xy, triangles, ticks, sigma_of(xy[triangles].mean(axis=1)), ground,
                            exact(points[:, ground]))
    source = int(np.argmin(np.abs(xy[:, 0]) + np.abs(xy[:, 1] - source_y)))
    potential = block.solve(block.point_source(block.node(source, 0.0)))
    r = np.linalg.norm(points - np.array([[0.0], [source_y], [0.0]]), axis=0)
    ring = (r >= 3) & (r <= 6)
    return np.abs(potential[ring] / exact(points[:, ring]) - 1)


def test_extruded_mesh_fills_the_block_exactly():
    xy, triangles, ticks = solve.grid_mesh(2.0, 1.0)
    points, tets, owner = solve.extrude(xy, triangles, [0.0, 0.5, 2.0])
    edges = points[:, tets[1:]] - points[:, tets[0]][:, None, :]
    volume = np.abs(np.linalg.det(edges.transpose(2, 1, 0))) / 6
    assert volume.sum() == pytest.approx(4 * 4 * 2)
    assert np.bincount(owner).tolist() == [6] * len(triangles)       # 3 tetrahedra x 2 layers each


def test_uniform_medium_matches_the_point_source_formula():
    sigma = 2e-4
    exact = lambda p: 1 / (4 * np.pi * sigma * np.linalg.norm(p, axis=0))
    coarse = solve_block(1.0, lambda c: np.full(len(c), sigma), exact)
    fine = solve_block(0.5, lambda c: np.full(len(c), sigma), exact)
    assert np.median(fine) < 0.002 and fine.max() < 0.015
    assert np.median(fine) < 0.4 * np.median(coarse)                 # second-order convergence


def test_tissue_that_conducts_better_along_the_cord():
    def exact(p):
        scaled = np.sqrt((p[0] ** 2 + p[1] ** 2) / WHITE_ACROSS + p[2] ** 2 / WHITE_ALONG)
        return 1 / (4 * np.pi * np.sqrt(WHITE_ACROSS ** 2 * WHITE_ALONG) * scaled)
    error = solve_block(0.5, lambda c: np.tile([WHITE_ACROSS, WHITE_ALONG], (len(c), 1)), exact)
    assert np.median(error) < 0.003


def test_interface_between_two_tissues():
    # source 2 mm into the CSF side of a flat CSF / cord interface: method of images
    below = 0.2e-3
    k = (CSF - below) / (CSF + below)

    def exact(p):
        r = np.sqrt(p[0] ** 2 + (p[1] - 2) ** 2 + p[2] ** 2)
        image = np.sqrt(p[0] ** 2 + (p[1] + 2) ** 2 + p[2] ** 2)
        with np.errstate(divide="ignore"):
            return np.where(p[1] >= 0, (1 / r + k / image) / (4 * np.pi * CSF), (1 + k) / (4 * np.pi * CSF * r))
    error = solve_block(0.5, lambda c: np.where(c[:, 1] > 0, CSF, below), exact, source_y=2.0)
    assert np.median(error) < 0.002 and error.max() < 0.015


def test_surface_source_injects_exactly_the_requested_current():
    xy, triangles, ticks = solve.grid_mesh(3.0, 1.0)
    ground, _ = solve.boundary_nodes(xy, triangles, len(ticks))
    top = np.flatnonzero(np.isclose(np.repeat(ticks, len(xy)), ticks[-1]))
    block = solve.Conductor(xy, triangles, ticks, np.full(len(triangles), 1e-3), np.setdiff1d(ground, top))
    load, area = block.surface_source(lambda x: np.isclose(x[2], ticks[-1]), current_ma=2.5)
    assert area == pytest.approx(36.0)
    assert load.sum() == pytest.approx(2.5)


# --- the stored fields ---------------------------------------------------------

@pytest.fixture(scope="module")
def field():
    return fields.load()


def test_field_is_symmetric_and_falls_with_depth_and_csf_thickness(field):
    z = np.linspace(0, 40, 9)
    shallow = field.potential(z, site=0, dcsf=3.2)
    assert np.allclose(shallow, field.potential(-z, site=0, dcsf=3.2), rtol=2e-3)
    assert np.all(np.diff(shallow) < 0)
    assert field.potential(0.0, site=12, dcsf=3.2) < shallow[0]             # deeper in the cord
    assert field.potential(0.0, site=0, dcsf=4.4) < shallow[0] < field.potential(0.0, site=0, dcsf=2.0)


def test_other_contacts_are_shifted_copies_of_the_same_solution(field):
    z = np.linspace(-20, 20, 41)
    one = field.potential(z, 3, 3.2)
    assert np.allclose(field.potential(z, 3, 3.2, contacts=((7.0, 1.0),)), field.potential(z - 7.0, 3, 3.2))
    guarded = field.potential(z, 3, 3.2, contacts=((0.0, 1.0), (-7.0, -0.5), (7.0, -0.5)))
    assert np.abs(guarded).max() < one.max()                                 # the anodes take potential away
    assert abs(field.recording(60.0, 3, 3.2)) < 0.02 * field.recording(0.0, 3, 3.2)   # a tripole sees only nearby


def test_posture_is_interpolated_between_solved_thicknesses(field):
    z = np.array([0.0, 3.0, 10.0])
    low, mid, high = (field.potential(z, 5, d) for d in (3.0, 3.1, 3.25))
    assert np.allclose(mid, low + (0.1 / 0.25) * (high - low))
    assert field.distance(0, 3.2) == pytest.approx(1.45 + 3.2 + 0.2, abs=0.02)   # lead axis to dura, CSF, depth
    with pytest.raises(ValueError):
        field.potential(z, 5, 6.0)


def test_layers_hide_the_fibers_from_the_electrode(field):
    # at the same distance, the layered field is flatter along the cord than a
    # point source in a uniform medium, so it drives the fibers far less
    from surrogate import fields as windows
    z = windows.node_positions(9.0)
    distance = field.distance(0, 3.2)
    uniform = windows.point_source_field(z, windows.sources_for("monopolar", distance))
    layered = -field.potential(z, 0, 3.2)
    ratio = np.abs(windows.drive(layered)).max() / np.abs(windows.drive(uniform)).max()
    assert 0.1 < ratio < 0.5


def test_population_is_spread_evenly_over_the_sites(field):
    d_um, offset, site = population.fibers(field.n_sites)
    assert len(d_um) == 300 and np.bincount(site).tolist() == [20] * 15
    assert d_um.min() >= 6 and d_um.max() <= 12 and np.all(np.abs(offset) <= 0.5)
    phi = population.stimulus(field, d_um[:3], offset[:3], site[:3], 3.2)
    assert phi.shape == (3, 51) and np.all(phi < 0)                           # cathodic


# --- the geometry and a fresh solve ----------------------------------------------

@pytest.fixture(scope="module")
def gmsh():
    try:
        import gmsh
    except Exception as error:                 # missing system libraries on a headless machine
        pytest.skip(f"gmsh is not usable here: {error}")
    return gmsh


def test_cross_section_has_every_tissue_and_a_hole_for_the_lead(gmsh):
    canal = geometry.Canal(dcsf=3.2)
    xy, triangles, site_nodes, lead_nodes = geometry.mesh_cross_section(canal, fineness=2.0)
    tissue = canal.tissue(xy[triangles].mean(axis=1))
    assert set(tissue) == set(range(len(geometry.TISSUES)))
    assert np.allclose(xy[site_nodes], canal.sites(), atol=1e-6)
    assert np.all(canal.tissue(canal.sites()) == geometry.TISSUES.index("white"))
    assert np.allclose(np.hypot(xy[lead_nodes, 0], xy[lead_nodes, 1] - canal.lead_y), canal.lead_radius)


def test_a_coarse_fresh_solve_reproduces_the_stored_field(gmsh, field):
    from fem import build
    z, potential, stats = build.contact_field(geometry.Canal(dcsf=3.0), fineness=2.0)
    assert stats["contact_area"] == pytest.approx(2 * np.pi * 0.65 * 3.0, rel=0.01)
    near = np.abs(z) <= 30
    stored = np.stack([field.potential(z[near], site, 3.0) for site in range(field.n_sites)])
    assert np.allclose(potential[:, near], stored, rtol=0.03)


# --- the retrained surrogate -------------------------------------------------------

@pytest.fixture(scope="module")
def retrained():
    pytest.importorskip("torch")
    import json
    from fem import surrogate
    from surrogate import train
    return surrogate, train, train.load_ensemble(surrogate.MODEL_PATH), json.loads(surrogate.RESULTS_PATH.read_text())


def test_retrained_surrogate_reproduces_reported_error_on_finite_element_fields(retrained):
    surrogate, train, ensemble, reported = retrained
    sets = surrogate.fem_splits(train.load(surrogate.DATA_PATH))
    assert len(sets["train"]["y"]) == reported["n"]["finite_element_train"] == 2400
    for name, limit_pct in [("fem_test", 0.3), ("fem_guarded", 0.6), ("fem_diameter", 0.3)]:
        error = train.summarize(ensemble.predict(sets[name])[0], sets[name]["log_thr"])["median_pct"]
        assert error == pytest.approx(reported["sets"][name]["both_field_types"]["median_pct"], abs=0.02)
        assert error < limit_pct


def test_retraining_fixes_the_population_without_hurting_point_sources(retrained):
    surrogate, train, ensemble, reported = retrained
    population_set = surrogate.population_set()
    before = train.summarize(train.load_ensemble().predict(population_set)[0], population_set["log_thr"])
    after = train.summarize(ensemble.predict(population_set)[0], population_set["log_thr"])
    assert before["median_pct"] > 2.0 and after["median_pct"] < 0.2
    for name in ("id_test", "ood_tripolar", "ood_far", "ood_diameter"):
        row = reported["sets"][name]
        assert row["both_field_types"]["median_pct"] <= row["point_sources_only"]["median_pct"] + 0.01


# --- the fiber model and the fast simulator on the finite-element fields -----------

def test_thinner_csf_recruits_fibers_the_same_pulse_misses():
    import nerve_3D as model
    model.load_mechanisms()
    fired = {}
    for dcsf in (2.0, 4.4):
        t, ecap, fired[dcsf] = model.simulate_site([10.0, 11.0], lambda z: model.fem_potential(0, dcsf, z),
                                                   model.fem_recording(0, dcsf), amp_ma=-9.0)
        amplitude = model.ecap_amplitude(t, ecap)
        assert (amplitude > 1e-6) == (fired[dcsf] > 0)
    assert fired[2.0] == 2 and fired[4.4] == 0


@pytest.fixture(scope="module")
def plant():
    from control import plant_fem
    from control.plant import EcapPlant
    return EcapPlant(plant_fem.DATA_PATH)


def test_fem_simulator_matches_the_full_model(plant):
    import json
    from control import plant_fem
    for ref in json.loads(plant_fem.REFERENCE_PATH.read_text()):
        ecap, fraction = plant.ecap(ref["current_ma"], ref["distance_mm"])
        assert abs(round(fraction * plant.n_fibers) - ref["fired"]) <= 1
        assert ecap == pytest.approx(ref["ecap_uv"], rel=0.02)


def test_fem_simulator_posture_is_csf_thickness(plant):
    assert plant.posture_range == (1.5, 5.25) and plant.baseline == 3.2
    near, far = plant.thresholds(2.0), plant.thresholds(4.4)
    assert np.all(near < far)
    assert plant.ecap(15.0, 2.0)[0] > plant.ecap(15.0, 3.2)[0] > plant.ecap(15.0, 4.4)[0]
    assert plant.ecap(15.0, 1.0) == plant.ecap(15.0, 1.5)                 # held at the edge of the range
