"""Physics checks for the fiber and ECAP model in nerve_3D.py.

Run from the repository root after `nrnivmodl`:  pytest
"""
import numpy as np
import pytest
from neuron import h

import nerve_3D as model


@pytest.fixture(scope="module", autouse=True)
def mechanisms():
    model.load_mechanisms()


def run_pulse(fiber, field_mv):
    """One stimulus pulse of the given field, simulated to TSTOP."""
    h.dt = model.DT
    h.finitialize(model.V_REST)
    h.continuerun(model.STIM_DELAY)
    fiber.set_field(field_mv)
    h.continuerun(model.STIM_DELAY + model.STIM_DUR)
    fiber.set_field(np.zeros_like(field_mv))
    h.continuerun(model.TSTOP)


def test_fiber_rests_at_minus_80_without_stimulus():
    fiber = model.Fiber(0, 9.0)
    run_pulse(fiber, np.zeros(len(fiber.nodes)))
    assert not fiber.fired()
    assert fiber.nodes[len(fiber.nodes) // 2](0.5).v == pytest.approx(model.V_REST, abs=0.1)


@pytest.mark.parametrize("diameter_um", [6.0, 9.0, 12.0])
def test_action_potential_conducts_at_a_plausible_speed(diameter_um):
    fiber = model.Fiber(0, diameter_um)
    first = int(np.argmin(np.abs(fiber.z - 20.0)))
    second = int(np.argmin(np.abs(fiber.z - 60.0)))
    t = h.Vector().record(h._ref_t)
    v_first = h.Vector().record(fiber.nodes[first](0.5)._ref_v)
    v_second = h.Vector().record(fiber.nodes[second](0.5)._ref_v)

    run_pulse(fiber, -3.0 * model.analytic_potential(1.0, fiber.z))   # strong cathodic pulse

    assert fiber.fired()
    t, v_first, v_second = map(np.array, (t, v_first, v_second))
    arrival = lambda v: t[np.argmax(v > model.SPIKE_THRESHOLD)]
    speed = (fiber.z[second] - fiber.z[first]) / (arrival(v_second) - arrival(v_first))   # m/s
    assert 4.0 < speed / diameter_um < 7.0    # mammalian myelinated fibers: ~4-6 m/s per um


def test_weak_pulse_does_not_fire():
    fiber = model.Fiber(0, 9.0)
    run_pulse(fiber, -0.1 * model.analytic_potential(5.0, fiber.z))
    assert not fiber.fired()


def test_closer_electrode_recruits_more_fibers_and_a_larger_ecap():
    diameters = np.linspace(7.0, 11.0, 6)
    results = {}
    for dist_mm in (3.0, 5.5):
        field = lambda z, d=dist_mm: model.analytic_potential(d, z)
        t, ecap, fired = model.simulate_site(diameters, field, dist_mm, amp_ma=-6.0)
        results[dist_mm] = (fired, model.ecap_amplitude(t, ecap))
    assert results[3.0][0] == len(diameters)
    assert results[3.0][0] > results[5.5][0]
    assert results[3.0][1] > results[5.5][1]


def test_comsol_potential_is_in_mv_and_held_outside_the_fem_domain():
    z = np.array([-10.0, 0.0, 5.0, 10.0, 30.0])
    phi = model.comsol_potential("FiberA_far.csv", z)
    assert 150.0 < phi[2] < 250.0            # ~197 mV per mA, not 0.197
    assert phi[0] == phi[1]
    assert phi[4] == phi[3]


def test_all_comsol_exports_are_present_with_exact_names():
    # the file names differ in case (FiberA vs fiberC), which matters on Linux
    for condition in model.SITES.values():
        for csv_name, _ in condition:
            assert (model.COMSOL_DIR / csv_name).is_file()
