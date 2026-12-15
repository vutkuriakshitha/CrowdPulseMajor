"""One test per identity rule. People are simulated as boxes plus ReID vectors, so no model is needed."""

import numpy as np
import pytest

from app.ai.perception.detector import Detection
from app.ai.perception.identity_tracker import assign_identities

FPS = 7.0
W, H = 60.0, 150.0


def _looks(n, seed=1):
    v = np.random.default_rng(seed).normal(size=(n, 512))
    return v / np.linalg.norm(v, axis=1, keepdims=True)


class Scene:
    """Boxes for known people; afterwards we can ask which ID each real person got in each frame."""

    def __init__(self, people=8, seed=1):
        self.looks, self.rng = _looks(people, seed), np.random.default_rng(seed + 100)
        self.frames, self.truth = [], []

    def add(self, people, noise=()):
        dets, truth = [], {}
        for who, (x, y, *conf) in people.items():
            e = self.looks[who] + self.rng.normal(scale=0.8 / np.sqrt(512), size=512)  # same person, about 0.6 alike
            x, y = x + self.rng.normal(scale=2), y + self.rng.normal(scale=2)
            d = Detection([x - W / 2, y, x + W / 2, y + H], conf[0] if conf else 0.8,
                          embedding=(e / np.linalg.norm(e)).astype(np.float32))
            dets.append(d)
            truth[who] = d.bbox
        for x, y in noise:
            e = self.rng.normal(size=512)
            dets.append(Detection([x, y, x + 40, y + 100], 0.5, embedding=(e / np.linalg.norm(e)).astype(np.float32)))
        self.frames.append(dets)
        self.truth.append(truth)

    def solve(self, **kw):
        out = assign_identities(self.frames, [k / FPS for k in range(len(self.frames))], **kw)
        ids = {}
        for truth, tracks in zip(self.truth, out):
            for who, box in truth.items():
                ids.setdefault(who, []).append(next((t.track_id for t in tracks if t.bbox == box), None))
        for tracks in out:  # holds for every scene: never the same ID twice in a frame
            assert len({t.track_id for t in tracks}) == len(tracks)
        return ids, out


def _only(ids):
    found = {i for i in ids if i is not None}
    assert len(found) == 1, f"expected one ID, got {found}"
    return found.pop()


def test_rule1_one_id_per_person():
    s = Scene()
    for k in range(60):
        s.add({0: (100 + 8 * k, 100), 1: (900 - 8 * k, 300), 2: (500, 500)})
    ids, _ = s.solve()
    assert sorted(_only(v) for v in ids.values()) == [1, 2, 3]


def test_rule2_retired_id_is_not_reused_by_a_new_person_at_the_same_place():
    s = Scene()
    for _ in range(20):
        s.add({0: (300, 200), 1: (800, 200)})
    for _ in range(5):
        s.add({1: (800, 200)})
    for _ in range(20):
        s.add({1: (800, 200), 2: (300, 200)})  # somebody else, exactly where person 0 stood
    ids, _ = s.solve()
    assert (_only(ids[0]), _only(ids[1]), _only(ids[2])) == (1, 2, 3)


@pytest.mark.parametrize("away_sec", [1, 3, 6])
def test_rule3_reentry_keeps_the_id_even_at_another_place(away_sec):
    s = Scene()
    for k in range(20):
        s.add({0: (200 - 8 * k, 200), 1: (800, 200)})
    for _ in range(int(away_sec * FPS)):
        s.add({1: (800, 200)})
    for k in range(20):
        s.add({1: (800, 200), 0: (40 + 8 * k, 330), 2: (1200, 250)})
    ids, _ = s.solve()
    assert (_only(ids[0]), _only(ids[1]), _only(ids[2])) == (1, 2, 3)


def test_rule4_no_swap_when_people_cross_and_one_is_hidden():
    s = Scene()
    for k in range(50):
        a, b = 100 + 14 * k, 786 - 14 * k
        people = {0: (a, 200)}
        if abs(a - b) > 45:  # person 1 is hidden behind person 0 while they overlap
            people[1] = (b, 195)
        s.add(people)
    ids, _ = s.solve()
    assert {_only(ids[0]), _only(ids[1])} == {1, 2}


def test_rule4_no_swap_when_two_people_meet_and_turn_back():
    """Position alone gets this wrong: it expects both to walk on."""
    s = Scene()
    for k in range(50):
        d = abs(25 - k) * 14
        s.add({0: (400 - d, 200), 1: (440 + d, 200)} if d > 20 else {0: (400 - d, 200)})
    ids, _ = s.solve()
    assert {_only(ids[0]), _only(ids[1])} == {1, 2}


def test_rule5_numbers_follow_first_appearance_without_gaps():
    s = Scene()
    rng = np.random.default_rng(5)
    for k in range(80):
        noise = [tuple(rng.uniform(0, 1500, 2))] if k % 3 == 0 else []  # false detections all over the place
        s.add({w: (150 + 250 * w, 200) for w in range(5) if k >= 12 * w}, noise)
    ids, out = s.solve()
    assert [_only(ids[w]) for w in range(5)] == [1, 2, 3, 4, 5]
    assert {t.track_id for f in out for t in f} == {1, 2, 3, 4, 5}


def test_rule6_unique_people_equals_highest_id_shown():
    """Also when extra frames are analysed in between: only people in REPORTED frames may use up a number."""
    s = Scene()
    for k in range(60):
        people = {0: (200, 200), 1: (600, 200)}
        if 21 <= k <= 23:
            people[2] = (1000, 200)  # only ever visible between two reported frames
        if k >= 40:
            people[3] = (1300, 200)
        s.add(people)
    report = [k % 5 == 0 for k in range(60)]
    _, out = s.solve(report=report)
    shown = {t.track_id for f, r in zip(out, report) if r for t in f}
    assert shown == {1, 2, 3}


def test_weak_flickering_object_is_not_a_person():
    s = Scene()
    for k in range(60):
        people = {0: (200 + 5 * k, 200)}
        if k % 3 == 0:
            people[1] = (900, 200, 0.36)
        s.add(people)
    _, out = s.solve()
    assert {t.track_id for f in out for t in f} == {1}


def test_second_box_on_the_same_person_gets_no_id():
    s = Scene()
    for k in range(20):
        s.add({0: (300, 200)})
        x1, y1, x2, _ = s.frames[-1][0].bbox
        s.frames[-1].append(Detection([x1 + 2, y1 + 2, x2 - 2, y1 + 90], 0.5, embedding=s.frames[-1][0].embedding))
    _, out = s.solve()
    assert all(len(f) == 1 for f in out)


def test_works_without_reid_and_on_empty_or_tiny_clips():
    frames = [[Detection([100 + 9 * k, 100, 160 + 9 * k, 250], 0.8)] for k in range(20)]
    out = assign_identities(frames, [k / FPS for k in range(20)])
    assert {t.track_id for f in out for t in f} == {1}
    assert assign_identities([], []) == []
    assert assign_identities([[], []], [0.0, 0.1]) == [[], []]
    assert len(assign_identities(frames[:1], [0.0])[0]) == 1
