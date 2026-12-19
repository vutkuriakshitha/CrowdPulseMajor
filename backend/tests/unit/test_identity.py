"""Final person IDs: no swaps when people cross, old ID back after leaving, numbers in order, no reuse."""
import numpy as np

from app.ai.perception.identity import Obs, resolve_identities

W, H = 1000, 600
RNG = np.random.default_rng(7)
BASE = {p: (lambda v: v / np.linalg.norm(v))(RNG.normal(size=64)) for p in "ABCDEFG"}


def _emb(person):
    v = BASE[person] + RNG.normal(scale=0.03, size=64)
    return (v / np.linalg.norm(v)).astype(np.float32)


def _box(foot_x, foot_y=450.0, h=120.0, w=50.0):
    return (foot_x - w / 2, foot_y - h, foot_x + w / 2, foot_y)


def _run(script):
    """script: {frame: [(tracker_tid, person, foot_x)]} -> (mapping, truth, info)."""
    frames, truth = [], {}
    for k in sorted(script):
        row = []
        for tid, person, fx in script[k]:
            row.append(Obs(k, tid, _box(fx), _emb(person)))
            truth[(k, tid)] = person
        frames.append(row)
    mapping, info = resolve_identities(frames, fps_eff=2.0, frame_w=W, frame_h=H)
    return mapping, truth, info


def _ids_by_person(mapping, truth):
    out = {}
    for key, pid in mapping.items():
        out.setdefault(truth[key], set()).add(pid)
    return out


def test_crossing_people_keep_their_ids_even_if_the_tracker_swaps():
    script = {}
    for k in range(12):
        a_x, b_x = 150 + 60 * k, 810 - 60 * k  # A walks right, B walks left, they cross near k=5
        t_a, t_b = (1, 2) if k < 6 else (2, 1)  # the tracker swaps the two numbers at the crossing
        script[k] = [(t_a, "A", a_x), (t_b, "B", b_x), (3, "C", 500)]
    mapping, truth, _ = _run(script)
    by_person = _ids_by_person(mapping, truth)
    assert all(len(ids) == 1 for ids in by_person.values()), by_person
    assert len({next(iter(v)) for v in by_person.values()}) == 3


def test_person_who_leaves_and_comes_back_gets_the_old_id():
    script = {}
    for k in range(30):
        row = [(2, "B", 300), (3, "C", 600)]
        if k < 10:
            row.append((1, "A", 880 + 10 * k))  # A walks off the right edge
        elif k >= 16:
            row.append((7, "A", 20 + 10 * (k - 16)))  # comes back in from the left, new tracker number
        script[k] = row
    mapping, truth, info = _run(script)
    by_person = _ids_by_person(mapping, truth)
    assert len(by_person["A"]) == 1, by_person
    assert info["ids"] == 3


def test_ids_follow_first_appearance_and_are_never_reused():
    script = {}
    for k in range(40):
        row = [(1, "B", 300)]
        if k >= 0:
            row.append((2, "C", 100))
        if 5 <= k < 15:
            row.append((3, "D", 700))  # D appears third, leaves at k=15
        if k >= 25:
            row.append((9, "E", 800))  # E arrives after D left: must get 4, not D's number
        script[k] = row
    mapping, truth, _ = _run(script)
    by_person = _ids_by_person(mapping, truth)
    assert by_person["C"] == {1} and by_person["B"] == {2}  # same frame: left to right
    assert by_person["D"] == {3}
    assert by_person["E"] == {4}


def test_nobody_shares_an_id_in_one_frame():
    script = {}
    for k in range(20):
        script[k] = [(1, "A", 100 + 5 * k), (2, "B", 140 + 5 * k), (3, "C", 180 + 5 * k), (4, "D", 700)]
    mapping, _truth, _ = _run(script)
    by_frame = {}
    for (k, _tid), pid in mapping.items():
        by_frame.setdefault(k, []).append(pid)
    assert all(len(v) == len(set(v)) for v in by_frame.values())


def test_works_without_any_fingerprints():
    frames = [[Obs(k, 1, _box(300 + 10 * k), None), Obs(k, 2, _box(700), None)] for k in range(8)]
    mapping, info = resolve_identities(frames, fps_eff=2.0, frame_w=W, frame_h=H, use_appearance=False)
    assert info["ids"] == 2 and mapping[(0, 1)] == 1 and mapping[(0, 2)] == 2


def _mix(a, b, share):
    v = share * BASE[a] + (1 - share) * BASE[b]
    return (v / np.linalg.norm(v)).astype(np.float32)


def _clip(n=20):
    """Three people who stay in view for the whole clip."""
    return [[Obs(k, t, _box(x), _emb(p)) for t, p, x in ((1, "A", 200), (2, "B", 450), (3, "C", 700))] for k in range(n)]


def test_faint_flickering_thing_is_not_a_person_but_a_faint_steady_person_is():
    frames = _clip()
    for k in (4, 5, 9, 13):  # a cat: taller than wide and seen 4 times, but never 3 frames in a row
        frames[k].append(Obs(k, 8, _box(950, 200, h=80, w=45), _emb("D"), 0.3))
    for k in (14, 15, 16, 17):  # somebody at the edge: just as faint, but there frame after frame
        frames[k].append(Obs(k, 9, _box(40), _emb("E"), 0.3))
    mapping, info = resolve_identities(frames, fps_eff=2.0, frame_w=W, frame_h=H)
    assert not any(tid == 8 for _k, tid in mapping)
    assert len({pid for (_k, tid), pid in mapping.items() if tid == 9}) == 1
    assert sorted(set(mapping.values())) == [1, 2, 3, 4]  # no gap in the numbers


def test_somebody_new_does_not_get_the_id_of_somebody_who_left():
    frames = _clip(24)
    for k in range(8):
        frames[k].append(Obs(k, 4, _box(900 + 10 * k), _emb("D")))  # D walks off to the right
    for k in range(14, 24):
        frames[k].append(Obs(k, 5, _box(30 + 10 * (k - 14)), _mix("D", "E", 0.35)))  # E is dressed a bit like D
    mapping, _ = resolve_identities(frames, fps_eff=2.0, frame_w=W, frame_h=H)
    assert mapping[(0, 4)] != mapping[(20, 5)]


def test_no_id_is_handed_back_when_two_people_fit_equally_well():
    frames = _clip(24)
    for k in range(8):  # D and E look alike, are in view together, and both leave
        frames[k].append(Obs(k, 4, _box(900 + 10 * k), _mix("D", "F", 0.6)))
        frames[k].append(Obs(k, 5, _box(60 - 5 * k), _mix("D", "G", 0.6)))
    for k in range(12, 24):
        frames[k].append(Obs(k, 6, _box(30 + 5 * (k - 12)), _emb("D")))  # could be either one
    mapping, _ = resolve_identities(frames, fps_eff=2.0, frame_w=W, frame_h=H)
    assert mapping[(20, 6)] not in {mapping[(0, 4)], mapping[(0, 5)]}


def _panned(seen_at):
    """D stands still and is hidden for a moment, exactly while the camera pans 800 px. New tracker number after."""
    pan = {k: 100.0 * min(max(k - 5, 0), 8) for k in range(20)}
    frames = [[Obs(k, t, _box(x + pan[k]), _emb(p)) for t, p, x in ((1, "A", 200), (2, "B", 400), (3, "C", 600))]
              for k in range(20)]
    for k in range(6):
        frames[k].append(Obs(k, 4, _box(1000 + pan[k]), _emb("D")))
    for k in range(13, 20):
        frames[k].append(Obs(k, 5, _box(seen_at + pan[k]), _emb("D")))
    return resolve_identities(frames, fps_eff=2.0, frame_w=2 * W, frame_h=2 * H,
                              camera_shift={k: (v, 0.0) for k, v in pan.items()})


def test_person_hidden_while_the_camera_pans_keeps_the_id():
    mapping, info = _panned(1000)
    assert mapping[(0, 4)] == mapping[(19, 5)]
    assert info["ids"] == 4


def test_place_is_judged_against_the_background_not_the_picture():
    mapping, _ = _panned(200)  # same spot in the PICTURE as before, but really 800 px away
    assert mapping[(0, 4)] != mapping[(19, 5)]


def test_second_box_on_one_person_is_not_a_second_person():
    frames = _clip(20)
    for k in range(10):
        frames[k].append(Obs(k, 4, _box(850), _emb("D"), 0.8))
    for k in range(8, 20):  # upper body only (legs hidden), on top of the first box for two frames, then alone
        frames[k].append(Obs(k, 5, (825.0, 330.0, 875.0, 390.0), _emb("D"), 0.6))
    for k in (14, 15):  # an extra box inside B's box
        frames[k].append(Obs(k, 6, (430.0, 340.0, 470.0, 420.0), _emb("B"), 0.5))
    mapping, info = resolve_identities(frames, fps_eff=7.0, frame_w=W, frame_h=H)
    assert info["ids"] == 4
    assert mapping[(0, 4)] == mapping[(19, 5)]
    assert all(sum(1 for (f, _t) in mapping if f == k) == 4 for k in range(20))  # nobody counted twice


def test_two_people_next_to_each_other_are_both_counted():
    frames = _clip(20)
    for k in range(20):
        frames[k].append(Obs(k, 4, _box(850), _emb("D")))
        frames[k].append(Obs(k, 5, _box(870), _mix("D", "E", 0.7)))  # dressed alike and overlapping all the time
    mapping, info = resolve_identities(frames, fps_eff=7.0, frame_w=W, frame_h=H)
    assert info["ids"] == 5 and len(mapping) == 100


def test_slow_crossing_where_boxes_show_both_people_is_put_right():
    frames = _clip(24)
    blend = {9: 0.8, 10: 0.65, 11: 0.5, 12: 0.5, 13: 0.35, 14: 0.2}
    for k in range(24):  # tracker 4 starts on D and ends on E, tracker 5 the other way round, without a sudden change
        share = 1.0 if k < 9 else blend.get(k, 0.0)
        frames[k].append(Obs(k, 4, _box(850), _mix("D", "E", share)))
        frames[k].append(Obs(k, 5, _box(890), _mix("E", "D", share)))
    mapping, info = resolve_identities(frames, fps_eff=7.0, frame_w=W, frame_h=H)
    assert info["ids"] == 5
    assert mapping[(0, 4)] == mapping[(23, 5)] and mapping[(0, 5)] == mapping[(23, 4)]


def test_leaving_at_one_edge_and_a_lookalike_at_another_edge_are_two_people():
    frames = _clip(24)
    for k in range(8):
        frames[k].append(Obs(k, 4, _box(900 + 10 * k), _emb("D")))
    for k in range(14, 24):  # passes the normal bar for a comeback, but nothing about the place supports it
        frames[k].append(Obs(k, 5, _box(30 + 10 * (k - 14)), _mix("D", "E", 0.62)))
    mapping, _ = resolve_identities(frames, fps_eff=2.0, frame_w=W, frame_h=H)
    assert mapping[(0, 4)] != mapping[(20, 5)]


def test_dropped_boxes_are_left_out_of_every_count(tmp_path):
    import cv2

    from app.ai.perception.detector import Detection
    from app.ai.perception.video_processor import process_video_file

    path = tmp_path / "clip.mp4"
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 5.0, (320, 240))
    frame = np.full((240, 320, 3), 90, np.uint8)
    frame[60:180, 40:90] = (30, 30, 200)
    frame[60:180, 200:250] = (200, 60, 30)
    for _ in range(12):
        out.write(frame)
    out.release()

    class FakeDetector:
        class info:  # noqa: N801
            name, backend = "fake", "fake"

        n = -1

        def detect(self, _frame):
            self.n += 1
            boxes = [([40, 60, 90, 180], 0.8), ([200, 60, 250, 180], 0.8)]
            if self.n in (0, 1):
                boxes.append(([280, 10, 310, 60], 0.3))  # faint, two frames only
            return [Detection(bbox=b, confidence=c) for b, c in boxes]

    zone = {"id": "z", "code": "A", "name": "A", "area_m2": 100.0,
            "polygon": [[0, 0], [1, 0], [1, 1], [0, 1]]}
    r = process_video_file(path, detector=FakeDetector(), venue_zones=[zone], static_filter=False, count_mode="detect")
    assert r.frames_processed == 12
    assert [p.count for p in r.timeline] == [2] * 12
    assert r.max_count == 2 and r.unique_tracks == 2
    assert len(r.sample_boxes) == 2
    assert all(sum(p.zone_counts.values()) <= 2 for p in r.timeline)


def test_short_piece_in_the_middle_of_a_walk_is_not_a_second_person():
    # the tracker cuts A's walk into three numbers; the middle piece must not become its own person
    script = {}
    for k in range(24):
        tid = 1 if k < 8 else (2 if k < 11 else 3)
        script[k] = [(tid, "A", 100 + 25 * k), (4, "B", 300), (5, "C", 700)]
    mapping, truth, info = _run(script)
    by_person = _ids_by_person(mapping, truth)
    assert len(by_person["A"]) == 1, by_person
    assert info["ids"] == 3

