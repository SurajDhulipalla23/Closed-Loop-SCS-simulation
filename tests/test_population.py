"""Checks for the wide fiber population and the reweighting behind it."""
import json

import numpy as np
import pytest

from control.plant import EcapPlant
from fem import fields, geometry, population
from validation import compare_posture
from validation import population as study


@pytest.fixture(scope="module")
def plant():
    return EcapPlant(study.PLANT_PATH)


@pytest.fixture(scope="module")
def field():
    return fields.load(fields.DORSAL_HALF_PATH)


def test_dorsal_half_sites_contain_the_original_block_and_stay_in_white_matter():
    sites = geometry.dorsal_half_sites()
    assert set(geometry.BLOCK_SITES) <= set(sites)
    canal = geometry.Canal(site_xd=sites)
    assert np.all(canal.tissue(canal.sites()) == geometry.TISSUES.index("white"))
    assert np.all(canal.sites()[:, 1] >= canal.cord_y)               # the dorsal half
    assert max(x for x, _ in sites) > 3.0                            # well beyond the dorsal columns


def test_dense_sites_fill_the_cell_of_every_site():
    coarse = np.array(geometry.dorsal_half_sites())
    sites, cell = geometry.dense_sites()
    sites = np.array(sites)
    assert np.bincount(cell).min() >= 8 and np.bincount(cell).max() == 16
    assert np.abs(sites - coarse[cell]).max() <= geometry.SITE_STEP / 2


def test_stored_fields_agree_where_the_two_site_layouts_overlap(field):
    block = fields.load()
    z = np.linspace(-30, 30, 121)
    for site in (0, 7, 14):
        same = int(np.flatnonzero((np.abs(field.site_x - block.site_x[site]) < 1e-6)
                                  & (np.abs(field.site_depth - block.site_depth[site]) < 1e-6))[0])
        a, b = block.potential(z, site, 3.2), field.potential(z, same, 3.2)
        assert np.abs(a - b).max() < 0.005 * np.abs(a).max()


def test_superset_has_one_fiber_in_every_band_of_diameters():
    d_um, offset, site = population.superset(4, n_per_site=30)
    low, high = population.SUPERSET_D_UM
    bands = np.floor((d_um - low) / ((high - low) / 30)).astype(int).reshape(4, 30)
    assert np.all(bands == np.arange(30))
    assert np.all((offset >= -0.5) & (offset < 0.5))
    assert np.array_equal(site, np.repeat(np.arange(4), 30))


def test_weights_select_the_block_and_the_narrow_diameters(plant, field):
    w = population.weights(field.site_x, field.site_depth, plant.site, plant.diameters,
                           **study.BLOCK, density=population.normal_density)
    inside = (field.site_x[plant.site] <= 1.0) & (field.site_depth[plant.site] <= 1.8)
    assert np.all(w[~inside] == 0) and np.all(w[plant.diameters > 12] == 0)
    assert np.unique(plant.site[w > 0]).size == len(geometry.BLOCK_SITES)
    assert plant.diameters[np.argmax(w)] == pytest.approx(9.0, abs=0.2)


def test_equal_weights_change_nothing(plant):
    same = plant.with_weights(np.full(plant.n_fibers, 3.0))
    assert same.ecap(8.0, 3.2) == pytest.approx(plant.ecap(8.0, 3.2))
    assert same.recruitment_current(0.1, 3.2) == pytest.approx(plant.recruitment_current(0.1, 3.2))


def test_zero_weight_removes_a_fiber_and_the_rest_fill_in(plant):
    thresholds = plant.thresholds(3.2)
    keep = thresholds > np.quantile(thresholds, 0.05)
    without = plant.with_weights(keep.astype(float))
    current = float(np.quantile(thresholds, 0.04))
    assert plant.ecap(current, 3.2)[0] > 0
    assert without.ecap(current, 3.2) == (0.0, 0.0)
    assert without.weights.sum() == pytest.approx(plant.n_fibers)
    with pytest.raises(ValueError):
        plant.with_weights(np.zeros(plant.n_fibers))


def test_doubling_every_threshold_doubles_the_current_needed(plant):
    doubled = plant.with_thresholds(2 * plant.thresholds_ma)
    assert doubled.ecap(16.0, 3.2) == pytest.approx(plant.ecap(8.0, 3.2))


def test_cells_of_identical_sub_fibers_are_the_plain_plant(plant):
    cells = np.repeat(plant.thresholds_ma[:, :, None], 4, axis=2)
    assert plant.with_cells(cells).ecap(8.0, 3.2) == pytest.approx(plant.ecap(8.0, 3.2))


def test_cells_recruit_a_fiber_part_by_part(plant):
    spread = np.array([0.8, 0.9, 1.1, 1.2])
    fine = plant.with_cells(plant.thresholds_ma[:, :, None] * spread)
    first = float(plant.thresholds(3.2).min())
    assert plant.ecap(0.95 * first, 3.2)[1] == 0
    assert fine.ecap(0.79 * first, 3.2)[1] == 0
    assert fine.ecap(0.81 * first, 3.2)[1] == pytest.approx(0.25 / plant.n_fibers)      # a quarter of one cell
    currents = np.linspace(0.7 * first, 3 * first, 40)
    recruited = [fine.ecap(c, 3.2)[1] for c in currents]
    assert np.all(np.diff(recruited) >= 0)
    assert fine.recruitment_current(0.1, 3.2) == pytest.approx(plant.recruitment_current(0.1, 3.2), rel=0.05)


def test_wide_population_plant_matches_the_full_model(plant):
    for row in json.loads(study.REFERENCE_PATH.read_text()):
        ecap, fraction = plant.ecap(row["current_ma"], row["distance_mm"])
        assert ecap == pytest.approx(row["ecap_uv"], rel=0.02)
        assert abs(round(fraction * plant.n_fibers) - row["fired"]) <= 2


def test_surrogate_is_accurate_on_the_wide_population():
    check = json.loads(study.check_path().read_text())
    assert check["all"]["n"] >= 500
    assert check["all"]["median_abs_pct"] < 0.5 and check["all"]["max_abs_pct"] < 2
    assert check["sites_outside_the_block"]["p95_abs_pct"] < 1
    assert check["diameter_above_12_um"]["p95_abs_pct"] < 1


def test_reweighting_reproduces_the_original_population(plant):
    """The block population picked out of the superset behaves like the
    300-fiber simulator that was built for it."""
    from control import plant_fem
    main, _ = study.populations()
    block = plant.with_weights(main[study.BLOCK_NARROW](plant))
    original = EcapPlant(plant_fem.DATA_PATH)
    for dcsf in study.POSTURES:
        a = compare_posture.features(block, dcsf, step=0.1)
        b = compare_posture.features(original, dcsf, step=0.1)
        assert a["ecap_threshold_ma"] == pytest.approx(b["ecap_threshold_ma"], rel=0.08)
        assert a["growth_rate_uv_per_ma"] == pytest.approx(b["growth_rate_uv_per_ma"], rel=0.15)


def test_reported_population_effect():
    results = json.loads((study.RESULTS / "population.json").read_text())
    rise = {name: row["pairs"][study.PAIR]["growth_rate_higher_pct"] for name, row in results["populations"].items()}
    published = results["populations"][study.HALF_WIDE]["pairs"][study.PAIR]["published_growth_rate_higher_pct"]
    # each widening lowers the rise; together they bring it to the published model's
    assert rise[study.BLOCK_NARROW] > rise[study.HALF_NARROW] > rise[study.HALF_WIDE]
    assert rise[study.BLOCK_NARROW] > rise[study.BLOCK_WIDE] > rise[study.HALF_WIDE]
    assert rise[study.BLOCK_NARROW] > 1.7 * published
    low, high = results["populations"][study.HALF_WIDE]["growth_rate_interval90_pct"]
    assert low < published < high
    drop = results["populations"][study.HALF_WIDE]["pairs"][study.PAIR]["ecap_threshold_lower_pct"]
    assert drop == pytest.approx(71.9, abs=5)


# --- the clinical electrodes and the MRG fiber ---------------------------------

def _rise(model, configuration, name):
    results = json.loads((study.RESULTS / f"population{study.suffix(model, configuration)}.json").read_text())
    return results["populations"][name]["pairs"][study.PAIR]


def test_guarded_cathode_is_more_sensitive_to_posture_than_one_cathode():
    one, guarded = EcapPlant(study.plant_path()), EcapPlant(study.plant_path("sweeney", "clinical"))
    ratio = lambda plant: plant.recruitment_current(0.1, 4.4) / plant.recruitment_current(0.1, 2.0)
    assert ratio(guarded) > 1.15 * ratio(one)


@pytest.mark.parametrize("model", ["sweeney", "mrg"])
def test_clinical_plants_match_the_full_model(model):
    plant = EcapPlant(study.plant_path(model, "clinical"))
    for row in json.loads(study.reference_path(model, "clinical").read_text()):
        ecap, fraction = plant.ecap(row["current_ma"], row["distance_mm"])
        assert ecap == pytest.approx(row["ecap_uv"], rel=0.05)
        assert round(fraction * plant.n_fibers) == pytest.approx(row["fired"], rel=0.03)


@pytest.mark.parametrize("model, median_limit, limit", [("sweeney", 0.5, 1.0), ("mrg", 1.5, 8.0)])
def test_surrogates_are_accurate_in_the_clinical_configuration(model, median_limit, limit):
    check = json.loads(study.check_path(model, "clinical").read_text())
    assert check["all"]["n"] >= 500 and check["all"]["max_abs_pct"] < limit
    assert check["all"]["median_abs_pct"] < median_limit
    assert abs(check["signed_mean_pct"]) < 0.5


def test_reported_effect_of_electrodes_and_fiber_model():
    """With the published model's electrodes the wide population is not
    enough; the MRG fiber closes part of the rest; neither reaches the
    published model's rise."""
    published = _rise("sweeney", "monopolar", study.HALF_WIDE)["published_growth_rate_higher_pct"]
    for model, configuration in (("sweeney", "monopolar"), ("sweeney", "clinical"), ("mrg", "clinical")):
        narrow = _rise(model, configuration, study.BLOCK_NARROW)["growth_rate_higher_pct"]
        wide = _rise(model, configuration, study.HALF_WIDE)["growth_rate_higher_pct"]
        assert wide < 0.75 * narrow                       # the population helps in every version
    one = _rise("sweeney", "monopolar", study.HALF_WIDE)["growth_rate_higher_pct"]
    guarded = _rise("sweeney", "clinical", study.HALF_WIDE)["growth_rate_higher_pct"]
    mrg = _rise("mrg", "clinical", study.HALF_WIDE)["growth_rate_higher_pct"]
    assert guarded > 1.4 * published and guarded > one + 100
    assert published < mrg < 0.85 * guarded
    for model in ("sweeney", "mrg"):
        drop = _rise(model, "clinical", study.HALF_WIDE)["ecap_threshold_lower_pct"]
        assert drop == pytest.approx(71.9, abs=6)
