from pyroscout import viz
from pyroscout.scenarios import demo_navigator


def test_frame_title_uses_the_runs_time_step():
    nav, _, _ = demo_navigator(seed=0)
    nav.dt = 0.2  # not the demo's 0.1 s
    result = nav.run(max_steps=6)
    title = viz._frame_title(result, 5)
    assert "t =  1.0s" in title
    assert "step 6/6" in title
    assert title.startswith("PyroScout: SEARCHING")


def test_frame_title_at_the_default_time_step():
    nav, _, _ = demo_navigator(seed=0)
    result = nav.run(max_steps=4)
    assert "t =  0.3s   step 4/4" in viz._frame_title(result, 3)
