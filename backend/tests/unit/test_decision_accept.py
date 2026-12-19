"""A busy zone raises an alert with Gradient Boosting actions, and an operator can accept one.

Real demo clips are often too quiet to reach the alert threshold, so this test sets one zone's metrics
directly to check the alert -> recommend -> accept path end to end through the API.
"""

from __future__ import annotations

import time
import uuid
from uuid import UUID

import httpx
import pytest

from app.api.deps import AuthUser, get_current_user
from app.application.use_cases.evaluate_risk import EvaluateVenueRiskUseCase
from app.domain.entities.crowd import ZoneMetrics
from app.infrastructure.persistence.database import SessionLocal, init_db
from app.infrastructure.persistence.repository import venue_to_dict
from app.infrastructure.persistence.seed import get_demo_venue
from app.infrastructure.persistence.twin_store import twin_store
from app.main import app


@pytest.fixture(autouse=True)
def override_auth():
    app.dependency_overrides[get_current_user] = lambda: AuthUser(
        id=str(uuid.uuid4()),
        username="test.operator",
        full_name="Test Operator",
        role="operator",
        organization="CrowdPulse Tests",
        unit="Automated",
    )
    yield
    app.dependency_overrides.clear()


@pytest.fixture(autouse=True)
async def cleanup_db_connections():
    yield
    from app.infrastructure.persistence.database import engine

    await engine.dispose()


@pytest.mark.asyncio
async def test_busy_zone_alert_can_be_accepted():
    await init_db()
    async with SessionLocal() as session:
        venue = await get_demo_venue(session)
        twin_store.load_venue(venue_to_dict(venue, include_cameras=True))

    zone_b = next(z for z in twin_store.venue["zones"] if z["code"] == "B")
    twin_store.set_zone_metrics(
        zone_b["id"],
        ZoneMetrics(
            zone_id=UUID(zone_b["id"]),
            timestamp=time.time(),
            count=60,
            density=4.5,
            mean_speed=0.3,
            opposing_flow=0.6,
            group_cohesion=0.5,
            abnormal_motion=0.4,
            exit_pressure=1.4,
            forecast_surge=0.8,
        ),
    )
    snapshot = EvaluateVenueRiskUseCase().execute(clear_alerts=True)

    alerts = [a for a in snapshot["alerts"] if a.get("zone_code") == "B"]
    assert alerts, "a zone at 4.5 people/m2 with slow, conflicting flow should raise an alert"
    alert = alerts[0]
    actions = alert.get("actions") or []
    assert actions, "the alert should carry recommended actions"
    assert all(0.0 <= float(a.get("confidence") or 0.0) <= 1.0 for a in actions)

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as ac:
        resp = await ac.post(
            "/api/v1/decisions/ack",
            json={"alert_id": alert["id"], "action_type": actions[0]["action_type"], "status": "accepted"},
        )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["ok"] is True
    assert body["action"]["status"] == "accepted"
    assert body["action"]["acked_by"] == "test.operator"

    twin_store.reset_all_to_no_data()
