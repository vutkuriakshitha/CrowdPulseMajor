"""Movement features shown on the Twin and Risk pages must mean what their names say."""

from app.ai.perception.analytics import TrackSample, compute_zone_analytics

PPM = 25.0  # pixels per metre used by compute_zone_analytics by default


def _walker(tid, x0, y0, vx, vy, n=10, dt=0.5):
    return [TrackSample(tid, "A", x0 + vx * PPM * dt * i, y0 + vy * PPM * dt * i, dt * i, 0.8) for i in range(n)]


def _run(samples):
    return compute_zone_analytics(samples, zone_areas={"A": 100.0}, latest_counts={"A": 2})["A"]


def test_one_stream_is_not_opposing():
    a = _run(_walker(1, 0, 0, 1.2, 0) + _walker(2, 0, 200, 1.2, 0))
    assert a["opposing_flow"] < 0.2
    assert 1.0 <= a["mean_speed"] <= 1.4


def test_two_opposite_streams_are_opposing():
    a = _run(_walker(1, 0, 0, 1.2, 0) + _walker(2, 600, 200, -1.2, 0))
    assert a["opposing_flow"] > 0.8


def test_people_wandering_apart_are_not_a_group_and_not_abnormal():
    a = _run(_walker(1, 0, 0, 1.2, 0) + _walker(2, 0, 500, 0, 1.2))
    assert a["group_cohesion"] == 0.0
    assert a["abnormal_motion"] == 0.0


def test_people_walking_side_by_side_are_a_group():
    a = _run(_walker(1, 0, 0, 1.2, 0) + _walker(2, 0, 20, 1.2, 0))  # 0.8 m apart
    assert a["group_cohesion"] == 1.0


def test_running_is_abnormal():
    a = _run(_walker(1, 0, 0, 3.0, 0) + _walker(2, 0, 300, 3.0, 0))
    assert a["abnormal_motion"] == 1.0
