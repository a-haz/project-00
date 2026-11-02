import math

from pyroscout.scenarios import demo_navigator, search_rescue_world

# The demo robot is a disc of radius 0.25 m (see demo_navigator).
ROBOT_RADIUS = 0.25


def test_start_and_victim_are_free_and_inside_the_arena():
    world, start = search_rescue_world()
    victim = world.heat_sources[0]
    # Start (2, 6) is 2.9 m left of wall A at x=4.9, so the disc is clear.
    assert not world.in_collision(start.x, start.y, radius=ROBOT_RADIUS)
    # Victim (14, 10.5) is right of wall B (x=10.1) and 1.5 m below the top edge.
    assert not world.in_collision(victim.x, victim.y, radius=ROBOT_RADIUS)


def test_start_and_victim_are_in_different_rooms():
    world, start = search_rescue_world()
    victim = world.heat_sources[0]
    # Left room ends at wall A (x=4.9), right room starts after wall B (x=10.1).
    assert start.x < 4.9
    assert victim.x > 10.1


def test_doorways_are_wide_enough_for_the_robot():
    world, _ = search_rescue_world()
    # Wall A door spans y in [5, 7]. At y=6 the disc is 1 m from each wall piece.
    assert not world.in_collision(5.0, 6.0, radius=ROBOT_RADIUS)
    # Wall B door spans y in [2, 4]. At y=3 the disc is 1 m from each wall piece.
    assert not world.in_collision(10.0, 3.0, radius=ROBOT_RADIUS)
    # Away from the doors the walls are solid.
    assert world.in_collision(5.0, 2.0, radius=ROBOT_RADIUS)
    assert world.in_collision(10.0, 8.0, radius=ROBOT_RADIUS)


def test_demo_navigator_places_robot_at_scenario_start():
    _, world, robot = demo_navigator(seed=0)
    _, start = search_rescue_world()
    assert (robot.x, robot.y, robot.theta) == (start.x, start.y, start.theta)
    assert robot.radius == ROBOT_RADIUS
    assert (world.width, world.height) == (16.0, 12.0)
    assert math.isclose(robot.v_max, 0.8)
