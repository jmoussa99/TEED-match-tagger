"""Suggest a SoccerNet-GAR label for each tagged event from T-DEED's own scores.

T-DEED and SoccerNet-GAR name some moments differently (a scoring shot is SHOT in T-DEED and GOAL
in GAR; a free kick is usually PASS or HIGH PASS in T-DEED), and T-DEED scores tackles far below
its detection threshold. A small logistic regression on the log of T-DEED's 12 class scores around
the event recovers much of this: on 436 labeled GAR clips, held out one match at a time, balanced
accuracy rises from 37.6% (T-DEED's top class) to about 59% (reports/gar_relabel_v1).

The model is a plain JSON file (scaler + coefficients) written by scripts/train_gar_relabeler.py,
so the app needs no scikit-learn. Suggestions are trained on class-balanced clips: treat them as a
second opinion for the reviewer, not as a replacement for the model's label.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

MODEL_PATH = Path(__file__).resolve().parent / "models" / "gar_relabeler.json"
WINDOW_S = 1.0     # seconds either side of the event whose peak scores are used
MIN_PROB = 0.6     # show a suggestion only when this sure (see reports/gar_relabel_v1, event check)
EPS = 1e-4         # log(score + EPS): T-DEED's tiny scores (e.g. tackles at 0.01) still carry signal


def features(scores: np.ndarray, frame: int, fps: float, half_s: float = WINDOW_S) -> np.ndarray:
    """log peak score of each of the 12 classes within ±half_s of `frame`.

    scores: (N, 1 + 12) per-frame probabilities (column 0 = background), as tdeed_runner returns.
    """
    h = int(round(half_s * fps))
    lo, hi = max(0, frame - h), min(len(scores), frame + h + 1)
    peak = scores[lo:hi, 1:].max(axis=0) if hi > lo else np.zeros(scores.shape[1] - 1)
    return np.log(peak + EPS)


@lru_cache(maxsize=1)
def load(path: Path = MODEL_PATH) -> dict | None:
    if not Path(path).is_file():
        return None
    m = json.loads(Path(path).read_text())
    for k in ("mean", "scale", "coef", "intercept"):
        m[k] = np.asarray(m[k], dtype=np.float64)
    return m


def predict_proba(x: np.ndarray, model: dict) -> np.ndarray:
    """x: (n, 12) features -> (n, n_classes) probabilities, classes in model['classes']."""
    z = ((np.atleast_2d(x) - model["mean"]) / model["scale"]) @ model["coef"].T + model["intercept"]
    z -= z.max(axis=1, keepdims=True)
    p = np.exp(z)
    return p / p.sum(axis=1, keepdims=True)


def suggest(scores: np.ndarray, seconds: list[float], fps: float) -> list[tuple[str, float]] | None:
    """(GAR label, probability) for events at the given times, or None if no model file.
    Callers show a suggestion only when its probability is at least MIN_PROB."""
    model = load()
    if model is None or len(seconds) == 0:
        return None if model is None else []
    x = np.stack([features(scores, int(round(s * fps)), fps) for s in seconds])
    p = predict_proba(x, model)
    best = p.argmax(axis=1)
    return [(model["classes"][i], float(p[k, i])) for k, i in enumerate(best)]
