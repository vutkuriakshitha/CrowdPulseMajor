"""Crowd analytics derived from tracked trajectories."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np


@dataclass
class TrackSample:
    track_id: int
    zone_code: str | None
    x: float
    y: float
    time_sec: float
    confidence: float
    height_px: float | None = None  # box height; a person is about 1.7 m tall, so this sets the local scale


_PERSON_HEIGHT_M = 1.7
_MOVING_MPS = 0.3     # slower than this counts as standing still
_RUNNING_MPS = 2.5    # faster than this counts as running
_GROUP_DIST_M = 1.2   # two people closer than this are in a group


def compute_zone_analytics(
    samples: list[TrackSample],
    *,
    zone_areas: dict[str, float],
    latest_counts: dict[str, int],
    pixels_per_meter: float = 25.0,
) -> dict[str, dict]:
    """Compute per-zone density, speed, opposing flow, congestion proxies."""
    by_track: dict[int, list[TrackSample]] = defaultdict(list)
    for s in samples:
        by_track[s.track_id].append(s)

    # per-zone accumulators
    speeds: dict[str, list[float]] = defaultdict(list)
    moves: dict[str, list[tuple[float, float]]] = defaultdict(list)  # (heading, metres moved) of real steps
    confs: dict[str, list[float]] = defaultdict(list)

    for tid, seq in by_track.items():
        seq = sorted(seq, key=lambda s: s.time_sec)
        if len(seq) < 2:
            if seq and seq[0].zone_code:
                confs[seq[0].zone_code].append(seq[0].confidence)
            continue
        for a, b in zip(seq, seq[1:]):
            dt = max(b.time_sec - a.time_sec, 1e-3)
            # metres from the person's own size where known (far people are small), else a fixed scale
            ppm = (a.height_px + b.height_px) / (2 * _PERSON_HEIGHT_M) if a.height_px and b.height_px else pixels_per_meter
            dist_m = float(np.hypot(b.x - a.x, b.y - a.y)) / max(ppm, 1e-6)
            speed_mps = dist_m / dt
            zc = b.zone_code or a.zone_code
            if not zc:
                continue
            speeds[zc].append(max(0.0, min(speed_mps, 3.5)))
            confs[zc].append(b.confidence)
            if speed_mps >= _MOVING_MPS:  # standing people only jitter; their "direction" means nothing
                moves[zc].append((float(np.arctan2(b.y - a.y, b.x - a.x)), dist_m))

    # people close together at the same moment (for group cohesion)
    by_time: dict[tuple[str, float], list[TrackSample]] = defaultdict(list)
    for s_ in samples:
        if s_.zone_code:
            by_time[(s_.zone_code, round(s_.time_sec, 3))].append(s_)
    near: dict[str, list[float]] = defaultdict(list)
    for (zc, _t), group in by_time.items():
        if len(group) < 2:
            near[zc].extend([0.0] * len(group))
            continue
        scale = np.array([(g.height_px / _PERSON_HEIGHT_M) if g.height_px else pixels_per_meter for g in group])
        pts = np.array([[g.x, g.y] for g in group]) / scale[:, None]
        d = np.hypot(pts[:, None, 0] - pts[None, :, 0], pts[:, None, 1] - pts[None, :, 1])
        np.fill_diagonal(d, np.inf)
        near[zc].extend((d.min(axis=1) <= _GROUP_DIST_M).astype(float).tolist())

    out: dict[str, dict] = {}
    for code, area in zone_areas.items():
        count = int(latest_counts.get(code, 0))
        density = count / max(area, 1e-6)
        sp = speeds.get(code, [])
        mean_speed = float(np.mean(sp)) if sp else 0.0
        # Opposing flow: two streams walking against each other. Headings of one stream agree (R1 high);
        # two opposite streams cancel in R1 but agree on their axis (R2 high). People wandering in all
        # directions give neither. So opposing = R2 - R1, weighted by distance walked.
        opposing = 0.0
        mv = moves.get(code, [])
        if len(mv) >= 4:
            th = np.array([m[0] for m in mv])
            w = np.array([m[1] for m in mv])
            w = w / max(float(w.sum()), 1e-9)
            r1 = float(np.hypot(np.sum(w * np.cos(th)), np.sum(w * np.sin(th))))
            r2 = float(np.hypot(np.sum(w * np.cos(2 * th)), np.sum(w * np.sin(2 * th))))
            opposing = float(np.clip(r2 - r1, 0.0, 1.0))
        # congestion: high density + low speed
        congestion = float(np.clip((density / 4.0) * (1.0 - min(mean_speed / 1.2, 1.0)), 0.0, 1.0))
        # abnormal motion: share of steps at running speed (walking is about 1.0-1.5 m/s)
        abnormal = float(np.clip(2.0 * np.mean(np.asarray(sp) >= _RUNNING_MPS), 0.0, 1.0)) if len(sp) >= 4 else 0.0
        # group cohesion: share of sightings with somebody else within arm's reach
        cohesion = float(np.mean(near[code])) if near.get(code) else 0.0
        # exit pressure proxy: density * opposing
        exit_pressure = float(np.clip(density / 3.0 + opposing * 0.5, 0.0, 2.0))

        out[code] = {
            "count": count,
            "density": round(density, 4),
            "mean_speed": round(mean_speed, 3),
            "opposing_flow": round(opposing, 3),
            "congestion_index": round(congestion, 3),
            "abnormal_motion": round(abnormal, 3),
            "group_cohesion": round(cohesion, 3),
            "exit_pressure": round(exit_pressure, 3),
            "avg_confidence": round(float(np.mean(confs[code])), 3) if confs.get(code) else 0.0,
            "speed_samples": len(sp),
        }
    return out
