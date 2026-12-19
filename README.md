<div align="center">

# C R O W D P U L S E

### From crowd signals to confident decisions.

An intelligent crowd analytics and decision-support platform for venue operations.
Turn CCTV and video into explainable risk insights, recommended actions, and a live digital twin.

<br />

`VISION` &nbsp; / &nbsp; `RISK` &nbsp; / &nbsp; `RESPONSE`

<br />

[Project](#the-project) &nbsp; · &nbsp;
[Run locally](#run-locally)

</div>

---

## The project

CrowdPulse is a crowd analytics and decision-support platform for venue operations. It turns CCTV or uploaded video into zone-level crowd insights, a Dynamic Crowd Risk Score (DCRS), explainable alerts, and recommended actions—so operators get more than a people count.

| OBSERVE | ASSESS | RESPOND |
|:--|:--|:--|
| Detect people in video and measure crowd conditions by zone | Calculate risk and explain alerts using crowd and venue signals | Recommend actions and support what-if exploration and incident reporting |

The dashboard brings the results together in a live venue digital twin. People detection uses YOLO, with dense-crowd counting support; action recommendations use Gradient Boosting.

### The decision loop

```mermaid
sequenceDiagram
    participant Video as CCTV or uploaded video
    participant Analytics as Crowd analytics
    participant Risk as Risk and recommendations
    participant Operator as Operations dashboard

    Video->>Analytics: Video frames
    Analytics->>Risk: Zone-level crowd metrics
    Risk->>Operator: Risk score, explanation, and suggested actions
    Operator->>Risk: Review or what-if scenario
```

## Run locally

### Requirements

Install Python, Node.js, and npm. The API uses SQLite by default, so PostgreSQL and Redis are not required for local startup.

### 1. Start the backend

```bash
cd backend
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

**Windows PowerShell:** activate the environment with `.\.venv\Scripts\Activate.ps1` instead.

The first start downloads the YOLO and person ReID model files once (about 15 MB), so it needs internet the first time.

The backend creates its local data directory automatically. Optional settings can go in `backend/.env`; see [`.env.example`](.env.example).

### 2. Start the frontend

Open a second terminal from the repository root:

```bash
cd frontend
npm install
NEXT_PUBLIC_API_URL=http://localhost:8000 npm run dev
```

**Windows PowerShell:** run `$env:NEXT_PUBLIC_API_URL = "http://localhost:8000"` before `npm run dev`.

The dashboard runs at `http://localhost:3000`; the sign-in page is at `http://localhost:3000/login`.

### Panel demo (Windows)

1. Double-click `start_backend.bat`, then `start_frontend.bat`. Keep both windows open.
2. Wait for `Application startup complete` in the backend window, then open http://localhost:3000 and sign in.
3. **Video Upload** → choose a real crowd clip → process it. A 12-second clip takes about 2–3 minutes on a laptop CPU, so do this before the panel starts.
4. Walk through Detection Proof → Live Digital Twin → Risk & Decisions → What-If Simulation → Incident Reports.

`start_backend.bat` sets `COUNT_MODE=detect`, so every person always gets a numbered box. Use a real video: the generated sample clips in `data/uploads/samples` are drawn shapes that YOLO does not see as people. Alerts and recommended actions only appear when a zone reaches a risk score of 60 or more, which needs a busy clip. Viva answers are in [`docs/VIVA_QA.md`](docs/VIVA_QA.md).

### Tests

```bash
cd backend
pip install -r requirements-dev.txt
pytest -q
```

The tests use a temporary database, so they never touch your real data.

### Demo accounts

The backend seeds these accounts for local walkthroughs:

| Username | Password | Role |
|:--|:--|:--|
| `tsp.operator` | `Operator@TS2026` | Operator |
| `tsp.admin` | `Admin@TS2026` | Admin |
| `stadium.ops` | `Stadium@TS2026` | Operator |

These are demo credentials only. Change them before deploying or handing the system over to a real venue.

<div align="center">

---

**CrowdPulse** &nbsp; · &nbsp; FastAPI + Next.js &nbsp; · &nbsp; YOLO + Gradient Boosting

</div>
