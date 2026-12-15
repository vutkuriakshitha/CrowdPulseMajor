"""Whole-clip person identity: one stable ID per real person.

An uploaded clip is complete before anything is drawn, so identities are settled over the WHOLE clip
first and only then numbered. That is what makes these rules possible:

  1. one ID per person, and never the same ID twice in a frame
  2. an ID is never given to somebody else
  3. a person who leaves and comes back gets their old ID, recognised by appearance (ReID)
  4. IDs do not swap when people cross or walk behind each other
  5. IDs are 1, 2, 3 ... in order of first appearance, with no gaps
  6. unique people == highest ID

Steps:
  A. tracklets   Match people frame to frame on movement AND appearance (Hungarian, one to one). When a
                 match looks doubtful the tracklet is ended instead of risking a swap.
                 A tracklet whose appearance changes for good half-way is cut there.
  B. linking     Join tracklets of the same person by appearance, best match first. Two tracklets that are
                 visible at the same time can never be joined.
  C. clean-up    Drop identities with too little evidence (false detections), THEN number the rest.

Positions are kept in stabilised coordinates (camera motion removed), so a hand-held or panning camera does
not look like everybody moving at once.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from app.ai.perception.detector import Detection
from app.ai.perception.tracker import Track, _centroid, _iou


@dataclass
class IdentityConfig:
    # --- step A: frame-to-frame matching
    max_coast_sec: float = 1.0       # a tracklet may be unseen this long before it ends
    min_sim: float = 0.30            # clear view, but looks less alike than this -> not the same person
    split_sim: float = 0.45          # looks before and after a moment less alike than this -> cut there
    split_window: int = 6            # ... comparing this many clear views on each side
    # --- step B: linking by appearance
    link_sim_near: float = 0.28      # similarity needed to join when the path simply continues after a short miss
    near_gap_sec: float = 1.5        # ... "short" means up to this long
    link_sim: float = 0.50           # similarity needed when the person was really gone (re-entry)
    link_sim_far: float = 0.62       # ... and when they were gone for far_gap_sec or more
    far_gap_sec: float = 8.0
    same_spot_bonus: float = 0.07    # reappearing in the same spot within 5 s lowers the bar by this much
    link_margin: float = 0.04        # for a re-entry, the best match must beat the runner-up by this much
    max_speed_h: float = 1.6         # fastest plausible movement, in body heights per second
    # --- step C: evidence needed to count as a person
    min_hits: int = 3
    min_conf: float = 0.45           # best detection of the person must reach this
    weak_conf: float = 0.40          # poles and signs: weak on average (below this) AND ...
    noise_conf: float = 0.32         # weaker than this on average -> never a person
    weak_rate: float = 0.60          # ... detected on and off (in fewer than this share of frames)
    fill_gap_sec: float = 0.6        # bridge detector misses up to this long, so boxes do not flicker


@dataclass
class _Obs:
    k: int                     # index into the analysed frames
    t: float
    box: list[float]           # image pixels
    pos: np.ndarray            # stabilised head point (top centre): stays put when legs get hidden
    h: float                   # stabilised box height
    conf: float
    emb: np.ndarray | None
    clear: bool                # True when the crop shows (almost) only this person


@dataclass
class _Tracklet:
    obs: list[_Obs] = field(default_factory=list)
    vel: np.ndarray = field(default_factory=lambda: np.zeros(2))

    @property
    def last(self) -> _Obs:
        return self.obs[-1]

    def add(self, o: _Obs) -> None:
        if self.obs:
            dt = max(o.t - self.last.t, 1e-3)
            v = (o.pos - self.last.pos) / dt
            a = 0.5 if len(self.obs) > 1 else 0.8
            self.vel = a * v + (1 - a) * self.vel
        self.obs.append(o)

    def gallery(self, n: int = 12) -> np.ndarray | None:
        """Most recent clear views; falls back to any view."""
        return _views(self.obs[-40:], n)


def _views(obs: list[_Obs], n: int) -> np.ndarray | None:
    vecs = [o.emb for o in obs if o.emb is not None and o.clear]
    if not vecs:
        vecs = [o.emb for o in obs if o.emb is not None]
    if not vecs:
        return None
    if len(vecs) > n:
        vecs = [vecs[i] for i in np.linspace(0, len(vecs) - 1, n).round().astype(int)]
    return np.stack(vecs)


def _set_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """How alike two sets of views are: typical best match, robust to a few bad crops and to turning round."""
    s = a @ b.T
    return float(0.5 * (np.mean(s.max(axis=1)) + np.mean(s.max(axis=0))) * 0.5 + 0.5 * np.mean(a, 0) @ np.mean(b, 0)
                 / max(np.linalg.norm(np.mean(a, 0)) * np.linalg.norm(np.mean(b, 0)), 1e-9))


# --------------------------------------------------------------------------- camera motion
class CameraMotion:
    """Follows the background and returns a 2x3 matrix from each frame to the first frame's coordinates."""

    def __init__(self, width: int = 640):
        self._w = width
        self._prev: np.ndarray | None = None
        self._total = np.eye(3)

    def update(self, frame: np.ndarray, boxes: list[list[float]]) -> np.ndarray:
        s = min(1.0, self._w / frame.shape[1])
        gray = cv2.cvtColor(cv2.resize(frame, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        prev, self._prev = self._prev, gray
        if prev is None or prev.shape != gray.shape:
            return self._total[:2].copy()
        mask = np.full(gray.shape, 255, np.uint8)
        for x1, y1, x2, y2 in boxes:
            cv2.rectangle(mask, (int(x1 * s), int(y1 * s)), (int(x2 * s), int(y2 * s)), 0, -1)
        step = self._step(gray, prev, mask)
        if step is not None:
            step[0, 2] /= s
            step[1, 2] /= s
            self._total = self._total @ step
        return self._total[:2].copy()

    @staticmethod
    def _step(cur: np.ndarray, prev: np.ndarray, mask: np.ndarray) -> np.ndarray | None:
        pts = cv2.goodFeaturesToTrack(cur, 300, 0.01, 8, mask=mask)
        if pts is None or len(pts) < 12:
            return None
        nxt, ok, _ = cv2.calcOpticalFlowPyrLK(cur, prev, pts, None, winSize=(21, 21), maxLevel=4)
        if nxt is None:
            return None
        ok = ok.ravel().astype(bool)
        a, b = pts.reshape(-1, 2)[ok], nxt.reshape(-1, 2)[ok]
        if len(a) < 12 or float(np.median(np.abs(a - b))) < 0.25:
            return None  # fixed camera: adding tiny estimates would only build up drift
        m, inl = cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC, ransacReprojThreshold=2.0)
        if m is None or inl is None or float(inl.mean()) < 0.4:
            return None
        return np.vstack([m, [0.0, 0.0, 1.0]])


# --------------------------------------------------------------------------- detections -> observations
def _covered(p: list[float], q: list[float]) -> float:
    """Overlap as a share of the smaller box."""
    inter = max(0.0, min(p[2], q[2]) - max(p[0], q[0])) * max(0.0, min(p[3], q[3]) - max(p[1], q[1]))
    return inter / max(1.0, min((p[2] - p[0]) * (p[3] - p[1]), (q[2] - q[0]) * (q[3] - q[1])))


def drop_duplicate_boxes(dets: list[Detection]) -> list[Detection]:
    """Remove a second box on the same person (e.g. upper body inside the full-body box)."""
    keep: list[Detection] = []
    for d in sorted(dets, key=lambda d: -d.confidence):
        x1, y1, x2, y2 = d.bbox
        area = max(1.0, (x2 - x1) * (y2 - y1))
        dup = False
        for q in keep:
            a1, b1, a2, b2 = q.bbox
            inter = max(0.0, min(x2, a2) - max(x1, a1)) * max(0.0, min(y2, b2) - max(y1, b1))
            q_area = max(1.0, (a2 - a1) * (b2 - b1))
            small_in_big = inter / min(area, q_area) > 0.88 and min(area, q_area) / max(area, q_area) > 0.40
            if small_in_big or inter / (area + q_area - inter) > 0.65:
                dup = True
                break
        if not dup:
            keep.append(d)
    return keep


def _is_clear(i: int, boxes: list[list[float]]) -> bool:
    """False when somebody else fills a good part of box i. Such a crop describes two people, so it must not
    become part of anybody's appearance. Somebody nearer the camera (feet lower in the picture) matters most."""
    x1, y1, x2, y2 = boxes[i]
    area = max(1.0, (x2 - x1) * (y2 - y1))
    for j, (a1, b1, a2, b2) in enumerate(boxes):
        if j == i:
            continue
        inter = max(0.0, min(x2, a2) - max(x1, a1)) * max(0.0, min(y2, b2) - max(y1, b1))
        if inter / area > (0.20 if b2 > y2 - 0.08 * (y2 - y1) else 0.45):
            return False
    return True


def _observations(k: int, t: float, dets: list[Detection], cam: np.ndarray | None) -> list[_Obs]:
    m = np.eye(3)[:2] if cam is None else cam
    scale = float(np.hypot(m[0, 0], m[1, 0])) or 1.0
    boxes = [list(map(float, d.bbox)) for d in dets]
    out = []
    for i, d in enumerate(dets):
        c = np.array([_centroid(boxes[i])[0], boxes[i][1], 1.0])
        out.append(_Obs(k, t, boxes[i], m @ c, max(1.0, (boxes[i][3] - boxes[i][1]) * scale), float(d.confidence),
                        getattr(d, "embedding", None), _is_clear(i, boxes)))
    return out


# --------------------------------------------------------------------------- A. tracklets
_NO = 1e6


def _match_cost(tr: _Tracklet, gal: np.ndarray | None, o: _Obs, step: float, cfg: IdentityConfig) -> float:
    last = tr.last
    dt = max(o.t - last.t, 1e-3)
    h = max(last.h, o.h)
    # velocity is trusted less the longer the person has been out of sight
    pred = last.pos + tr.vel * min(dt, 0.6)
    dist = min(float(np.linalg.norm(o.pos - pred)), float(np.linalg.norm(o.pos - last.pos)) * 1.15)
    gate = h * (0.30 + 1.1 * min(dt, 1.5))
    if dist > gate:
        return _NO
    if max(last.h, o.h) / min(last.h, o.h) > 1.9:
        return _NO
    motion = dist / gate
    if gal is None or o.emb is None:
        return 0.15 + 0.85 * motion if dt <= 2.5 * step else _NO
    sim = float(np.sort(gal @ o.emb)[-3:].mean())
    both_clear = o.clear and last.clear
    if sim < (cfg.min_sim if both_clear else cfg.min_sim - 0.10):
        return _NO
    if dt > 1.5 * step and sim < cfg.min_sim + 0.10:
        return _NO  # was out of sight: needs a better look before the ID is trusted again
    return 0.45 * motion + 0.55 * (1.0 - sim) / (1.0 - cfg.min_sim)


def _build_tracklets(frames: list[list[_Obs]], times: list[float], cfg: IdentityConfig) -> list[_Tracklet]:
    step = float(np.median(np.diff(times))) if len(times) > 1 else 0.1
    live: list[_Tracklet] = []
    done: list[_Tracklet] = []
    for t, obs in zip(times, frames):
        coast = max(cfg.max_coast_sec, 1.5 * step)
        done += [tr for tr in live if t - tr.last.t > coast]
        live = [tr for tr in live if t - tr.last.t <= coast]
        used: set[int] = set()
        if live and obs:
            gals = [tr.gallery() for tr in live]
            cost = np.array([[_match_cost(tr, g, o, step, cfg) for o in obs] for tr, g in zip(live, gals)])
            for r, c in zip(*linear_sum_assignment(cost)):
                if cost[r, c] < 1.35:
                    live[r].add(obs[c])
                    used.add(int(c))
        for i, o in enumerate(obs):
            if i not in used:
                tr = _Tracklet()
                tr.add(o)
                live.append(tr)
    return done + live


def _split_changed(obs: list[_Obs], cfg: IdentityConfig) -> list[list[_Obs]]:
    """Cut a tracklet where it stops looking like the same person.

    When two people merge into one box and separate again, the box can carry on with the wrong one. Frame to
    frame that change is gradual, but comparing the views before and after shows it clearly."""
    w = cfg.split_window
    view = [i for i, o in enumerate(obs) if o.emb is not None and o.clear]
    if len(view) < 2 * 3:
        return [obs]
    e = np.stack([obs[i].emb for i in view])
    best, cut = 1.0, None
    for c in range(3, len(view) - 2):
        a, b = e[max(0, c - w): c].mean(0), e[c: c + w].mean(0)
        sim = float(a @ b / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-9))
        if sim < best:
            best, cut = sim, c
    if cut is None or best >= cfg.split_sim:
        return [obs]
    at = view[cut]
    return _split_changed(obs[:at], cfg) + _split_changed(obs[at:], cfg)


# --------------------------------------------------------------------------- B. linking
def _handover_frames(a: list[_Obs], b: list[_Obs]) -> set[int] | None:
    """Frames in which both exist, if that is only a double box on one person while one tracklet takes over from
    the other (at most 2 frames, boxes on top of each other). None = really two people."""
    at = {o.k: o for o in a}
    both = [(at[o.k], o) for o in b if o.k in at]
    if len(both) > 2:
        return None
    for p, q in both:
        if _covered(p.box, q.box) < 0.5:
            return None
    return {p.k for p, _ in both}


def _gap_ok(a: list[_Obs], b: list[_Obs], cfg: IdentityConfig) -> tuple[bool, float, float]:
    """Could one person have made both paths? Checks every hand-over between the two.

    Returns (possible, shortest gap in seconds, jump across that gap in body heights)."""
    if _handover_frames(a, b) is None:
        return False, 0.0, 0.0
    tagged = sorted([(o.k, 0, o) for o in a] + [(o.k, 1, o) for o in b], key=lambda x: x[0])
    gap, jump = float("inf"), 0.0
    for (_, s1, p), (_, s2, q) in zip(tagged, tagged[1:]):
        if s1 == s2:
            continue
        dt = max(q.t - p.t, 1e-3)
        d = float(np.linalg.norm(q.pos - p.pos)) / max(p.h, q.h)
        if dt < gap:
            gap, jump = dt, d
        if d > 0.6 + cfg.max_speed_h * dt:
            return False, gap, jump
    return True, gap, jump


def _needed_similarity(gap: float, jump: float, shortest: int, cfg: IdentityConfig) -> float:
    if shortest >= 3 and gap <= cfg.near_gap_sec and jump <= 0.35 + 0.8 * gap:
        # same place a moment later: position is evidence too, so appearance only has to agree roughly
        return cfg.link_sim_near + (cfg.link_sim - cfg.link_sim_near) * (gap / cfg.near_gap_sec) ** 2
    need = cfg.link_sim + (cfg.link_sim_far - cfg.link_sim) * min(1.0, gap / cfg.far_gap_sec)
    if shortest < 3:
        need += 0.04  # one or two crops are weak evidence
    elif jump <= 0.30 and gap <= 5.0:
        need -= cfg.same_spot_bonus  # somebody standing still who was hidden by a passer-by
    return need


def _link(tracklets: list[list[_Obs]], cfg: IdentityConfig) -> list[list[_Obs]]:
    groups: list[list[_Obs] | None] = list(tracklets)
    views = [_views(g, 24) for g in groups]
    n = len(groups)
    score = np.full((n, n), -1.0)
    gaps = np.zeros((n, n))

    def rate(i: int, j: int) -> None:
        s = -1.0
        if views[i] is not None and views[j] is not None:
            ok, gaps[i, j], jump = _gap_ok(groups[i], groups[j], cfg)
            gaps[j, i] = gaps[i, j]
            if ok:
                sim = _set_similarity(views[i], views[j])
                if sim >= _needed_similarity(gaps[i, j], jump, min(len(groups[i]), len(groups[j])), cfg):
                    s = sim
        score[i, j] = score[j, i] = s

    for i in range(n):
        for j in range(i + 1, n):
            rate(i, j)

    while n:
        i, j = np.unravel_index(int(np.argmax(score)), score.shape)
        if score[i, j] < 0:
            break
        if gaps[i, j] > cfg.near_gap_sec:
            # re-entry: refuse to guess between two look-alikes that are on screen together
            rival = max((score[a, b] for a, skip in ((i, j), (j, i)) for b in range(n)
                         if b != skip and groups[b] is not None and len(groups[b]) >= 3
                         and {o.k for o in groups[b]} & {o.k for o in groups[skip]}), default=-1.0)
            if rival > score[i, j] - cfg.link_margin:
                score[i, j] = score[j, i] = -1.0
                continue
        best_at: dict[int, _Obs] = {}
        for o in groups[i] + groups[j]:
            if o.k not in best_at or o.conf > best_at[o.k].conf:
                best_at[o.k] = o
        groups[i] = [best_at[k] for k in sorted(best_at)]
        groups[j] = None
        views[i] = _views(groups[i], 24)
        score[j, :] = score[:, j] = -1.0
        for b in range(n):
            if b != i and groups[b] is not None:
                rate(min(i, b), max(i, b))
    return [g for g in groups if g]


# --------------------------------------------------------------------------- C. clean-up and numbering
def _is_person(obs: list[_Obs], n_frames: int, step: float, cfg: IdentityConfig) -> bool:
    need = min(cfg.min_hits, max(1, n_frames // 3))  # very short clips cannot offer more
    if len(obs) < need or max(o.conf for o in obs) < cfg.min_conf:
        return False
    mean_conf = float(np.mean([o.conf for o in obs]))
    # share of frames with a detection, leaving out the time the person was away
    away = max(1, round(cfg.max_coast_sec / step))
    frames = 1 + sum(q.k - p.k if q.k - p.k <= away else 1 for p, q in zip(obs, obs[1:]))
    return mean_conf >= cfg.weak_conf or (mean_conf >= cfg.noise_conf and len(obs) / frames >= cfg.weak_rate)


def _fill(obs: list[_Obs], times: list[float], frames_cam: list[np.ndarray | None], cfg: IdentityConfig) -> list[_Obs]:
    """Bridge short detector misses by moving the box in a straight line between the two sightings."""
    out = [obs[0]]
    for p, q in zip(obs, obs[1:]):
        if 1 < q.k - p.k and q.t - p.t <= cfg.fill_gap_sec:
            for k in range(p.k + 1, q.k):
                a = (times[k] - p.t) / max(q.t - p.t, 1e-6)
                box = [(1 - a) * u + a * v for u, v in zip(p.box, q.box)]
                out.append(_Obs(k, times[k], box, (1 - a) * p.pos + a * q.pos, p.h, min(p.conf, q.conf), None, False))
        out.append(q)
    return out


def assign_identities(
    detections: list[list[Detection]],
    times: list[float],
    *,
    cameras: list[np.ndarray | None] | None = None,
    report: list[bool] | None = None,
    config: IdentityConfig | None = None,
) -> list[list[Track]]:
    """Give every detection its person ID.

    detections   per analysed frame; ``Detection.embedding`` holds the ReID vector (may be None)
    times        seconds, same length
    cameras      per frame 2x3 matrix to stabilised coordinates (None = fixed camera)
    report       which frames are shown to the user; IDs are numbered by first appearance in THOSE frames
    returns      per analysed frame, the people in it as ``Track`` objects
    """
    cfg = config or IdentityConfig()
    n = len(detections)
    cameras = cameras or [None] * n
    report = report or [True] * n
    frames = [_observations(k, times[k], drop_duplicate_boxes(d), cameras[k]) for k, d in enumerate(detections)]

    step = float(np.median(np.diff(times))) if n > 1 else 0.1
    tracklets = [part for tr in _build_tracklets(frames, times, cfg) for part in _split_changed(tr.obs, cfg)]
    people = _link(tracklets, cfg)
    people = [_fill(p, times, cameras, cfg) for p in people if _is_person(p, n, step, cfg)]
    people = [p for p in people if any(report[o.k] for o in p)]

    def first_seen(p: list[_Obs]):
        o = next(o for o in p if report[o.k])
        return o.k, o.box[0]  # same frame: left to right

    people.sort(key=first_seen)
    out: list[list[Track]] = [[] for _ in range(n)]
    for pid, p in enumerate(people, start=1):
        for seen, o in enumerate(p, start=1):
            out[o.k].append(Track(pid, o.box, o.conf, _centroid(o.box), age=o.k - p[0].k + 1, hits=seen, confirmed=True))
    return out
