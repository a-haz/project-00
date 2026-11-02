import math

import numpy as np

from pyroscout.geometry import Pose
from pyroscout.mapping import OccupancyGrid
from pyroscout.mapping.occupancy_grid import bresenham, nearest_free
from pyroscout.sensors import Lidar2D
from pyroscout.world import Rectangle, World


def test_coordinate_roundtrip():
    g = OccupancyGrid(10, 10, 0.1)
    cx, cy = g.world_to_grid(3.14, 6.28)
    wx, wy = g.grid_to_world(cx, cy)
    assert abs(wx - 3.14) <= 0.1 and abs(wy - 6.28) <= 0.1
    assert g.in_bounds(0, 0) and not g.in_bounds(-1, 0)


def test_bresenham_endpoints():
    cells = bresenham(0, 0, 3, 1)
    assert cells[0] == (0, 0)
    assert cells[-1] == (3, 1)


def test_update_marks_occupied_and_free():
    world = World(6, 6, obstacles=[Rectangle(3.9, 0.0, 0.2, 6.0)])
    lidar = Lidar2D(num_beams=180, fov=2 * math.pi, max_range=10.0, noise_std=0.0)
    g = OccupancyGrid(6, 6, 0.1)
    scan = lidar.scan(Pose(2.0, 3.0, 0.0), world)
    g.update(scan)

    # The +x beam (index 90) struck the wall; that endpoint cell is occupied.
    ex, ey = scan.endpoints()[90]
    wx, wy = g.world_to_grid(ex, ey)
    assert g.prob[wy, wx] > 0.6
    fx, fy = g.world_to_grid(3.0, 3.0)  # between robot and wall
    assert g.prob[fy, fx] < 0.4
    assert g.known_mask[fy, fx]


def test_clearance_transform():
    g = OccupancyGrid(2, 2, 0.1)  # 20x20 cells
    g.log_odds[10, 10] = 5.0  # one occupied cell
    clr = g.clearance_m()
    assert clr[10, 10] == 0.0
    assert clr[10, 15] > 0.4  # ~5 cells = 0.5 m away


def test_costmap_inflation():
    g = OccupancyGrid(2, 2, 0.1)
    g.log_odds[10, 10] = 5.0
    cm = g.costmap(occ_threshold=0.5, inflate_radius=0.25)  # ~2 cells
    assert cm[10, 10]
    assert cm[10, 12]
    assert not cm[10, 18]


def test_find_frontiers():
    g = OccupancyGrid(2, 2, 0.1)
    g.log_odds[:, :10] = -2.0  # left half observed-free, right half unknown
    xs = {c[0] for c in g.find_frontiers()}
    assert 9 in xs  # free cells bordering the unknown region
    assert 5 not in xs  # interior free cells are not frontiers


def test_nearest_free_cell():
    g = OccupancyGrid(2, 2, 0.1)
    g.log_odds[10, 10] = 5.0
    assert g.nearest_free_cell(10, 10) != (10, 10)


def test_nearest_free_searches_ring_by_ring():
    blocked = np.zeros((5, 5), dtype=bool)
    assert nearest_free(blocked, (2, 2)) == (2, 2)  # a free cell is its own answer
    blocked[1:4, 1:4] = True
    x, y = nearest_free(blocked, (2, 2))
    assert max(abs(x - 2), abs(y - 2)) == 2  # first free ring around the block
    assert nearest_free(blocked, (-3, 2))[0] == 0  # starting outside the grid is fine
    assert nearest_free(np.ones((5, 5), dtype=bool), (2, 2)) is None
    assert nearest_free(blocked, (2, 2), max_radius=1) is None


def test_bresenham_steps_are_neighbours_in_every_octant():
    for x1, y1 in [(5, 2), (2, 5), (-2, 5), (-5, 2), (-5, -2), (-2, -5), (2, -5), (5, -2)]:
        cells = bresenham(0, 0, x1, y1)
        assert cells[0] == (0, 0)
        assert cells[-1] == (x1, y1)
        assert len(cells) == max(abs(x1), abs(y1)) + 1
        for (ax, ay), (bx, by) in zip(cells, cells[1:], strict=False):
            assert max(abs(bx - ax), abs(by - ay)) == 1


def test_missed_beams_mark_their_end_cell_free():
    # The walls are out of range, so no beam hits anything.
    world = World(20, 20)
    lidar = Lidar2D(num_beams=90, fov=2 * math.pi, max_range=3.0, noise_std=0.0)
    g = OccupancyGrid(20, 20, 0.1)
    scan = lidar.scan(Pose(10.0, 10.0, 0.0), world)
    assert not scan.hit_mask.any()
    g.update(scan)

    ex, ey = scan.endpoints()[0]
    cx, cy = g.world_to_grid(ex, ey)
    assert g.log_odds[cy, cx] < 0.0
    assert g.log_odds.max() == 0.0


def test_repeated_updates_saturate_at_clamp():
    world = World(6, 6, obstacles=[Rectangle(3.9, 0.0, 0.2, 6.0)])
    lidar = Lidar2D(num_beams=180, fov=2 * math.pi, max_range=10.0, noise_std=0.0)
    g = OccupancyGrid(6, 6, 0.1, l_clamp=3.0)
    scan = lidar.scan(Pose(2.0, 3.0, 0.0), world)
    for _ in range(20):
        g.update(scan)
    assert g.log_odds.max() == 3.0
    assert g.log_odds.min() == -3.0
