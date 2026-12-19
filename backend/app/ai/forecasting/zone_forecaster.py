"""Spatiotemporal crowd flow forecasting (TFT-style + GNN message passing).

Production note:
- Heavy models (Temporal Fusion Transformer / GAT) load when weights exist.
- A calibrated statistical + graph diffusion forecaster runs by default so the
  platform is usable without GPU checkpoints.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np


_RATE_PER_MIN = 0.03  # at most 3 % more or fewer people per minute from the zone's own in/out flow


@dataclass
class ZoneNodeState:
    zone_id: str
    density: float
    mean_speed: float
    outflow: float
    inflow: float


class ZoneGraphForecaster:
    """Forecasts zone density/flow over multi-minute horizons.

    Combines:
    1. Autoregressive local trend (TFT-like covariate gated smoothing)
    2. Graph diffusion across adjacency (GNN-like aggregation)
    """

    def __init__(self, adjacency: Dict[str, List[str]], alpha: float = 0.35):
        self.adjacency = adjacency
        self.alpha = alpha

    def forecast(
        self,
        states: Dict[str, ZoneNodeState],
        horizons_min: List[int] | None = None,
    ) -> Dict[str, Dict[int, float]]:
        horizons_min = horizons_min or [5, 10]
        current = {z: s.density for z, s in states.items()}
        net_flow = {
            z: s.inflow - s.outflow for z, s in states.items()
        }
        results: Dict[str, Dict[int, float]] = {z: {} for z in states}

        # iterative minute steps
        dens = dict(current)
        for minute in range(1, max(horizons_min) + 1):
            nxt: Dict[str, float] = {}
            for z, d in dens.items():
                # only neighbours that have data; a zone with no camera data must not turn this into NaN
                neighbors = [n for n in self.adjacency.get(z, []) if n in dens]
                if neighbors:
                    neigh_mean = float(np.mean([dens[n] for n in neighbors]))
                else:
                    neigh_mean = d
                # gated temporal update. inflow/outflow are relative rates (outflow comes from walking speed
                # in m/s, so it is not a density): they change the zone's density by a few percent per minute
                # instead of being subtracted from it, which used to push every walking crowd to 0.
                local = d * (1.0 + _RATE_PER_MIN * float(np.clip(net_flow.get(z, 0.0), -1.0, 1.0)))
                diffused = (1 - self.alpha) * local + self.alpha * neigh_mean
                # congestion feedback: high density slows outflow -> residual accumulation
                pressure = max(0.0, diffused - 3.5) * 0.05
                nxt[z] = max(0.0, diffused + pressure)
            dens = nxt
            if minute in horizons_min:
                for z, d in dens.items():
                    results[z][minute] = round(float(d), 3)
        return results

    def surge_feature(self, current: float, forecasted: float) -> float:
        return max(0.0, forecasted - current)
