"""Bring back the last analysed video's zone scores after the backend restarts.

Live zone metrics are kept in memory (twin_store), so without this a restart (crash, laptop sleep,
closing the window) leaves every page on "no data" until a video is analysed again. Each video analysis
already saves its zone metrics as risk snapshots; this reloads the newest run's snapshots and re-scores them.
"""

from __future__ import annotations

import logging

from pydantic import ValidationError
from sqlalchemy import select

from app.application.use_cases.evaluate_risk import EvaluateVenueRiskUseCase
from app.domain.entities.crowd import ZoneMetrics
from app.infrastructure.persistence.database import SessionLocal
from app.infrastructure.persistence.models import DetectionRunModel, RiskSnapshotModel
from app.infrastructure.persistence.twin_store import twin_store

logger = logging.getLogger(__name__)


async def restore_latest_run_to_twin() -> int:
    """Load the newest completed detection run's zone metrics into the twin. Returns zones restored."""
    zone_ids = set(twin_store.zone_meta_by_id())
    if not zone_ids:
        return 0
    async with SessionLocal() as session:
        run = (
            await session.execute(
                select(DetectionRunModel)
                .where(DetectionRunModel.status == "completed")
                .order_by(DetectionRunModel.created_at.desc())
                .limit(1)
            )
        ).scalar_one_or_none()
        if run is None:
            return 0
        snaps = (
            await session.execute(
                select(RiskSnapshotModel).where(RiskSnapshotModel.detection_run_id == run.id)
            )
        ).scalars().all()

    restored = 0
    for snap in snaps:
        zid = str(snap.zone_id)
        if zid not in zone_ids or not snap.metrics:
            continue
        try:
            twin_store.set_zone_metrics(zid, ZoneMetrics(**snap.metrics))
        except (ValidationError, TypeError):
            continue
        restored += 1
    if restored:
        EvaluateVenueRiskUseCase().execute(clear_alerts=True)
    return restored
