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
Two steps. First, a frame-to-frame tracker follows each box by position and overlap. Then, once the whole
clip has been analysed, an ID clean-up step looks at every person's appearance: a 512-number fingerprint
from a trained re-identification model (yolo26n-reid, trained on the MSMT17 dataset; never faces). It cuts
a track where the appearance suddenly changes (two people swapped while crossing) and joins pieces that
are the same person (someone who left and came back). A join after a long gap needs a stricter match, and
is refused when a second person looks nearly as similar. Two pieces seen in the same frame are never
joined, so one frame never shows an ID twice. IDs are numbered 1, 2, 3... and never reused. Faint,
flickering, wide boxes (a cat, part of a cart) are not counted as people.
If the model can't be loaded, a colour fingerprint of head, body and legs is used instead.
Evidence: `backend/app/ai/perception/identity.py`, `backend/app/ai/perception/reid.py`,
`backend/tests/unit/test_identity.py`.

**Is the count 100% accurate?**
No. On a 12-second street clip with about 40 people (counted by eye), it reported 45 unique people. The
extra IDs come from a few people who are hidden for a while and look different when they reappear, so
they get a second ID. With colour matching alone it reported 52. "People in frame" follows the detector,
so very small or heavily hidden people can be missed.

**How is DCRS calculated?**
`DCRS = 100 · sigmoid(b + Σ wᵢ · φᵢ)` over eleven factors such as density against safe capacity, speed
drop, opposing flow, exit pressure, forecast surge, weather and historical hotspot. 60 and above raises
an alert; 80 and above is critical. Event phase and historical hotspot are venue settings, not
measurements, and are the same for every zone (0.5 and 0.2), so the order of the zones comes only from
what the camera saw.

**How does the forecast work?**
Each zone's density changes by at most 3% a minute from its own in and out flow, and is nudged 3% a
minute towards its neighbours (the zone graph). The 5 and 10 minute values feed the "forecast surge"
factor. It is a simple model, not a trained transformer, and the panel should hear that.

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
34 automated backend tests (`cd backend && pytest -q`), a full API rehearsal
(`python scripts/day23_verify.py`), and a frontend type check and production build.
