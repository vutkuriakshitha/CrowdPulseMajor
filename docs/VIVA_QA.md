# CrowdPulse — Viva Q&A (Day 24)

Short, honest answers for the panel. Each one can be backed by a file in this repo.

## The four planned questions

**1. Why Gradient Boosting for recommendations?**
We compared Gradient Boosting, Random Forest and HistGradientBoosting on 3,000 multi-factor crowd-risk
scenarios (75/25 split). Gradient Boosting had the best F1-micro (0.998) and exact match (0.991), gives a
confidence per action, and is built into scikit-learn, so it runs reliably on a Windows laptop. A safety
layer then blocks unsafe actions such as closing the last open exit.
Evidence: `docs/ML_RECOMMENDER.md`, `backend/scripts/benchmark_recommender.py`.

**2. Where is the dataset from?**
- Person detection: public YOLOv8n weights trained on COCO (person class). We did not train a detector.
- Person re-identification: public `yolo26n-reid` weights trained on MSMT17.
- Recommendations: synthetic multi-factor scenarios with rule-derived action labels, because real
  operator decision logs need a venue's SOPs and data-sharing approval.
- Videos: any CCTV clip an admin uploads; the demo uses a real public crowd clip.
Evidence: `docs/DATASET.md`.

**3. What is unique compared with normal people counting?**
CrowdPulse does not stop at a count. It goes video → stable person IDs → zone density, speed and flow →
a Dynamic Crowd Risk Score (DCRS, 0–100) → an explanation of which factors pushed the score up →
ranked actions with confidence → what-if simulation → an incident report. The operator sees *why* a zone
is risky and *what to do*, not just *how many*.
Evidence: `docs/DCRS_ALGORITHM.md`, Risk & Decisions and What-If pages.

**4. Level A versus a future pilot?**
Level A (this project) is one venue, uploaded video or one live camera per zone, on a laptop CPU.
Level B would add multi-camera fusion, calibrated camera-to-floor mapping, a GPU edge box per site, and
calibration of DCRS weights on a venue's real incident history.
Evidence: "After Level A" in `docs/LEVEL_A_25_DAY_PLAN.md`; longer-term research ideas in `docs/FUTURE_SCOPE.md`.

## Likely follow-up questions

**How do person IDs stay stable?**
Each person gets an ID from movement and appearance (a 512-number ReID fingerprint per person crop).
Matching is one-to-one (Hungarian algorithm), so two people never share an ID in a frame. When a match
is doubtful, the track is ended instead of risking a swap, and pieces are joined later by appearance.
A person who leaves and returns gets their old ID back if they look the same. IDs are never reused.
Evidence: `backend/app/ai/perception/identity_tracker.py`, `backend/tests/unit/test_identity_tracker.py`.

**Is the count 100% accurate?**
No. On an 80-second CCTV test clip with 11 real people, it counted 13 unique people (22 before the ReID
tracker). The extra IDs came from a person half hidden behind a sign and a person who returned after
16 seconds looking different. Very small or heavily hidden people can be missed.

**How is DCRS calculated?**
`DCRS = 100 · sigmoid(b + Σ wᵢ · φᵢ)` over eleven factors such as density against safe capacity, speed
drop, opposing flow, exit pressure, forecast surge, weather and historical hotspot. 60 and above raises
an alert; 80 and above is critical.

**What happens with a very dense crowd where people can't be separated?**
In `auto` mode CrowdPulse switches to a density-map model (DM-Count) and shows a heatmap with zone
counts instead of individual IDs. For the panel we run `COUNT_MODE=detect` so IDs are always shown.

**Why do zones show "no data" on a fresh install?**
Zones are only scored from real detections. Nothing is pre-filled, so every number on screen comes
from a processed video. After a restart, the backend reloads the last analysed video's zone scores.

**Does it need a GPU?**
No. Everything runs on CPU. A 12-second 4K clip with about 40 people takes roughly 2–3 minutes on the
team laptop, so process the panel clip before the demo and open the finished result.

**What did you test?**
31 automated backend tests (`cd backend && pytest -q`), a full API rehearsal
(`python scripts/day23_verify.py`), and a frontend type check and production build.
