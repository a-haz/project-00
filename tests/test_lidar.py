import math

import numpy as np

from pyroscout.geometry import Pose
from pyroscout.sensors import Lidar2D
from pyroscout.world import Rectangle, World

# cast_rays solves the ray/segment intersection in closed form (no grid or
# step marching), so with noise off the only error is float rounding.
TOL = 1e-9


def _single_beam(**kw):
    kw.setdefault("noise_std", 0.0)
    kw.setdefault("max_range", 20.0)
    # fov=0 with one beam gives a single offset of 0: the beam follows the heading.
    return Lidar2D(num_beams=1, fov=0.0, **kw)


def test_single_beam_hits_wall_at_known_distance():
    scan = _single_beam().scan(Pose(3.0, 5.0, 0.0), World(10, 10))
    assert scan.ranges.shape == (1,)
    assert abs(scan.ranges[0] - 7.0) < TOL
    assert scan.hit_mask.all()


def test_heading_rotates_the_beam():
    scan = _single_beam().scan(Pose(3.0, 2.0, math.pi / 2), World(10, 10))
    assert abs(scan.ranges[0] - 8.0) < TOL


def test_oblique_beam_distance():
    # From (2, 5) with slope 1/2 the beam meets the x=10 wall at (10, 9).
    theta = math.atan2(4.0, 8.0)
    scan = _single_beam().scan(Pose(2.0, 5.0, theta), World(10, 10))
    assert abs(scan.ranges[0] - math.hypot(8.0, 4.0)) < TOL
    assert np.allclose(scan.endpoints(), [[10.0, 9.0]], atol=1e-9)


def test_four_beams_measure_each_wall():
    lidar = Lidar2D(num_beams=4, max_range=20.0, noise_std=0.0)
    # Full circle: no duplicate beam at +pi.
    assert np.allclose(lidar.offsets, [-math.pi, -math.pi / 2, 0.0, math.pi / 2])
    scan = lidar.scan(Pose(3.0, 4.0, 0.0), World(10, 10))
    # -x wall at 3, -y wall at 4, +x wall at 7, +y wall at 6.
    assert np.allclose(scan.ranges, [3.0, 4.0, 7.0, 6.0], atol=TOL)


def test_partial_fov_includes_both_edges():
    lidar = Lidar2D(num_beams=3, fov=math.pi, max_range=20.0, noise_std=0.0)
    assert np.allclose(lidar.offsets, [-math.pi / 2, 0.0, math.pi / 2])
    scan = lidar.scan(Pose(3.0, 4.0, 0.0), World(10, 10))
    assert np.allclose(scan.ranges, [4.0, 7.0, 6.0], atol=TOL)


def test_obstacle_face_is_measured_before_wall():
    world = World(10, 10, obstacles=[Rectangle(7.0, 4.0, 1.0, 2.0)])
    lidar = Lidar2D(num_beams=4, max_range=20.0, noise_std=0.0)
    scan = lidar.scan(Pose(5.0, 5.0, 0.0), world)
    # Only the +x beam is blocked, by the obstacle's left face at x=7.
    assert np.allclose(scan.ranges, [5.0, 5.0, 2.0, 5.0], atol=TOL)


def test_no_hit_returns_max_range():
    lidar = Lidar2D(num_beams=36, max_range=2.0, noise_std=0.0)
    scan = lidar.scan(Pose(5.0, 5.0, 0.3), World(10, 10))
    assert np.all(scan.ranges == 2.0)
    assert not scan.hit_mask.any()


def test_noise_is_not_added_to_misses():
    lidar = Lidar2D(num_beams=36, max_range=2.0, noise_std=0.5, seed=1)
    scan = lidar.scan(Pose(5.0, 5.0, 0.0), World(10, 10))
    assert np.all(scan.ranges == 2.0)


def test_seeded_noise_is_reproducible_and_close_to_truth():
    world = World(10, 10)
    pose = Pose(4.0, 6.0, 0.2)
    a = Lidar2D(num_beams=60, max_range=20.0, noise_std=0.02, seed=7).scan(pose, world)
    b = Lidar2D(num_beams=60, max_range=20.0, noise_std=0.02, seed=7).scan(pose, world)
    truth = Lidar2D(num_beams=60, max_range=20.0, noise_std=0.0).scan(pose, world)
    assert np.array_equal(a.ranges, b.ranges)
    assert not np.array_equal(a.ranges, truth.ranges)
    # 0.2 m is 10 sigma; with a fixed seed this is deterministic anyway.
    assert np.max(np.abs(a.ranges - truth.ranges)) < 0.2


def test_noisy_ranges_are_clipped_to_valid_interval():
    # Walls sit just inside max range and right next to the sensor, so large
    # noise would push readings past both limits without the clip.
    lidar = Lidar2D(num_beams=90, max_range=1.0, noise_std=0.5, seed=3)
    scan = lidar.scan(Pose(0.05, 0.95, 0.0), World(1.0, 1.0))
    assert scan.ranges.min() >= 0.0
    assert scan.ranges.max() <= 1.0


def test_scan_angles_are_a_copy_and_absolute_angles_wrap():
    lidar = Lidar2D(num_beams=4, max_range=20.0, noise_std=0.0)
    scan = lidar.scan(Pose(5.0, 5.0, math.pi), World(10, 10))
    scan.angles[:] = 0.0
    assert np.allclose(lidar.offsets, [-math.pi, -math.pi / 2, 0.0, math.pi / 2])

    scan = lidar.scan(Pose(5.0, 5.0, math.pi), World(10, 10))
    absolute = scan.absolute_angles()
    assert np.all(absolute >= -math.pi) and np.all(absolute < math.pi)
    # Heading pi plus offsets [-pi, -pi/2, 0, pi/2] is [0, pi/2, -pi, -pi/2] after wrapping.
    assert np.allclose(absolute, [0.0, math.pi / 2, -math.pi, -math.pi / 2], atol=1e-12)
