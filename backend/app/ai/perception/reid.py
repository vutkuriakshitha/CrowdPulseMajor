"""Person re-identification (ReID): turns a person crop into an appearance vector.

Two crops of the same person give vectors that point the same way (cosine similarity near 1), crops of
different people do not. The tracker uses this to keep IDs apart when people cross, and to give a person
their old ID back when they return.

Model: yolo26n-reid (Ultralytics, trained on the MSMT17 person ReID dataset), 512 numbers per crop.
It runs on OpenCV's own DNN engine (OpenCV 5, which `pip install ultralytics` brings in), so no extra package
is needed. With an older OpenCV it uses onnxruntime if that is installed.
"""

from __future__ import annotations

import logging
import urllib.request
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from app.core.config import settings

logger = logging.getLogger(__name__)

_MODEL_DIR = Path(__file__).resolve().parents[3] / "models"
_MODEL_URL = "https://github.com/ultralytics/assets/releases/download/v8.4.0/{name}"
_CROP_H, _CROP_W = 320, 160
_BATCH = 16


def _model_path(name: str) -> Path:
    """The model file in backend/models, downloaded once if it is missing."""
    path = Path(name) if Path(name).is_absolute() else _MODEL_DIR / name
    if path.exists() and path.stat().st_size > 1_000_000:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    logger.info("Downloading ReID model %s (one time) ...", path.name)
    with urllib.request.urlopen(_MODEL_URL.format(name=path.name), timeout=60) as res:  # noqa: S310
        tmp.write_bytes(res.read())
    tmp.replace(path)
    return path


class PersonReID:
    def __init__(self, model_name: str | None = None):
        path = str(_model_path(model_name or settings.reid_model_name))
        # Warm up with the largest batch embed() will ever send. On Windows, OpenCV's DNN engine crashes the
        # whole process (cv2.pyd, 0xc0000409) when a later batch is bigger than the first one it ran.
        probe = np.zeros((_BATCH, 3, _CROP_H, _CROP_W), np.float32)
        try:
            net = cv2.dnn.readNetFromONNX(path)

            def run(batch: np.ndarray) -> np.ndarray:
                net.setInput(batch)
                return net.forward()

            run(probe)
        except cv2.error:  # OpenCV 4.x cannot run this model
            import onnxruntime

            session = onnxruntime.InferenceSession(path, providers=["CPUExecutionProvider"])

            def run(batch: np.ndarray) -> np.ndarray:
                return session.run(None, {session.get_inputs()[0].name: batch})[0]

            run(probe)
        self._run = run

    def embed(self, frame: np.ndarray, boxes: list[list[float]]) -> list[np.ndarray | None]:
        """One unit-length vector per box (None where the box is too small to describe)."""
        h, w = frame.shape[:2]
        out: list[np.ndarray | None] = [None] * len(boxes)
        crops, where = [], []
        for i, (x1, y1, x2, y2) in enumerate(boxes):
            a, b = max(0, int(round(x1))), max(0, int(round(y1)))
            c, d = min(w, int(round(x2))), min(h, int(round(y2)))
            if c - a < 8 or d - b < 16:
                continue
            interp = cv2.INTER_AREA if d - b > _CROP_H else cv2.INTER_LINEAR
            crops.append(cv2.resize(frame[b:d, a:c], (_CROP_W, _CROP_H), interpolation=interp))
            where.append(i)
        for s in range(0, len(crops), _BATCH):
            vecs = self._run(cv2.dnn.blobFromImages(crops[s: s + _BATCH], 1 / 255.0, swapRB=True))
            for i, v in zip(where[s: s + _BATCH], vecs):
                n = float(np.linalg.norm(v))
                if n > 1e-9:
                    out[i] = (v / n).astype(np.float32)
        return out


@lru_cache(maxsize=1)
def get_person_reid() -> PersonReID | None:
    """The shared ReID model, or None if it cannot be loaded (tracking then uses movement only)."""
    if not settings.reid_enabled:
        return None
    try:
        reid = PersonReID()
        logger.info("Loaded person ReID model=%s", settings.reid_model_name)
        return reid
    except Exception as exc:  # noqa: BLE001
        logger.warning("ReID model unavailable (%s). Tracking by movement only: re-entry IDs will not be kept.", exc)
        return None
