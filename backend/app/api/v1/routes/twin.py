from fastapi import APIRouter, Depends

from app.api.deps import AuthUser, require_admin
from app.application.use_cases.evaluate_risk import EvaluateVenueRiskUseCase
from app.infrastructure.persistence.twin_store import twin_store

router = APIRouter()


@router.get("/snapshot")
async def twin_snapshot():
    uc = EvaluateVenueRiskUseCase()
    return uc.execute()


@router.get("/zones")
async def twin_zones():
    return twin_store.venue["zones"]


@router.post("/reset-metrics")
async def reset_demo_metrics(_: AuthUser = Depends(require_admin)):
    """Clear live zone metrics, alerts and decisions so every zone shows "no data" again. Admin only.

    Zones are only scored from real detections (no seeded demo densities), so after a reset the twin
    waits for the next processed video.
    """
    twin_store.reset_all_to_no_data()
    return EvaluateVenueRiskUseCase().execute(clear_alerts=True)
