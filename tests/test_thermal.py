import math

import numpy as np

from pyroscout.geometry import Pose
from pyroscout.sensors import ThermalSensor
from pyroscout.world import HeatSource, Rectangle, World


def _thermal(**kw):
    kw.setdefault("intensity_noise", 0.0)
    kw.setdefault("bearing_noise", 0.0)
    return ThermalSensor(**kw)


def test_measured_intensity_follows_inverse_square_model():
    world = World(20, 20, heat_sources=[HeatSource(9, 5, intensity=50.0)])
    (det,) = _thermal().sense(Pose(5, 5, 0.0), world)
    # d = 4, so I0 / (d^2 + 1) = 50 / 17.
    assert abs(det.intensity - 50.0 / 17.0) < 1e-12


def test_range_estimate_uses_reference_intensity():
    # A source twice as strong as the calibration value looks closer:
    # measured = 200 / 10 = 20, so d_est = sqrt(100 / 20 - 1) = 2 instead of 3.
    world = World(10, 10, heat_sources=[HeatSource(8, 5, intensity=200.0)])
    (det,) = _thermal(reference_intensity=100.0).sense(Pose(5, 5, 0.0), world)
    assert abs(det.est_range - 2.0) < 1e-9


def test_source_beyond_max_range_is_ignored():
    world = World(20, 20, heat_sources=[HeatSource(15, 5, intensity=100.0)])
    assert _thermal(max_range=5.0).sense(Pose(5, 5, 0.0), world) == []
    assert len(_thermal(max_range=15.0).sense(Pose(5, 5, 0.0), world)) == 1


def test_weak_source_below_threshold_is_ignored():
    # 1 / (3^2 + 1) = 0.1
    world = World(10, 10, heat_sources=[HeatSource(8, 5, intensity=1.0)])
    assert _thermal(detect_threshold=0.2).sense(Pose(5, 5, 0.0), world) == []
    assert len(_thermal(detect_threshold=0.05).sense(Pose(5, 5, 0.0), world)) == 1


def test_narrow_fov_rejects_off_axis_source():
    # Source at 45 degrees to the left of the heading.
    world = World(10, 10, heat_sources=[HeatSource(7, 7, intensity=100.0)])
    assert _thermal(fov=math.radians(60)).sense(Pose(5, 5, 0.0), world) == []
    (det,) = _thermal(fov=math.radians(120)).sense(Pose(5, 5, 0.0), world)
    assert abs(det.bearing - math.pi / 4) < 1e-12


def test_only_unoccluded_sources_are_reported():
    world = World(
        10,
        10,
        obstacles=[Rectangle(6.5, 3.0, 0.2, 1.5)],
        heat_sources=[
            HeatSource(8, 3, intensity=100.0),  # behind the obstacle
            HeatSource(8, 7, intensity=100.0),  # clear line of sight
        ],
    )
    dets = _thermal().sense(Pose(5, 5, 0.0), world)
    assert len(dets) == 1
    est = dets[0].estimated_position(Pose(5, 5, 0.0))
    assert np.allclose(est, [8.0, 7.0], atol=1e-9)


def test_seeded_noise_is_reproducible():
    world = World(10, 10, heat_sources=[HeatSource(8, 6, intensity=100.0)])
    a = ThermalSensor(seed=11).sense(Pose(5, 5, 0.0), world)
    b = ThermalSensor(seed=11).sense(Pose(5, 5, 0.0), world)
    clean = _thermal().sense(Pose(5, 5, 0.0), world)
    assert a == b
    assert a != clean


def test_field_at_sums_sources_over_a_grid():
    world = World(
        10,
        10,
        heat_sources=[HeatSource(2, 5, intensity=100.0), HeatSource(8, 5, intensity=50.0)],
    )
    xs, ys = np.meshgrid(np.linspace(0, 10, 5), np.linspace(0, 10, 3))
    field = _thermal().field_at(xs, ys, world)
    assert field.shape == (3, 5)
    # At (5, 5) both sources are 3 m away: 100/10 + 50/10.
    mid = _thermal().field_at(np.array(5.0), np.array(5.0), world)
    assert abs(float(mid) - 15.0) < 1e-12


def test_field_at_is_zero_without_sources():
    field = _thermal().field_at(np.zeros(4), np.zeros(4), World(10, 10))
    assert np.array_equal(field, np.zeros(4))
