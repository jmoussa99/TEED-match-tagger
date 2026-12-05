"""Suggest SoccerNet-GAR's GOAL label for shots that T-DEED itself thinks may have scored.

T-DEED and SoccerNet-GAR name a scoring shot differently: GAR labels it GOAL, T-DEED labels it
SHOT and gives its GOAL class only a small score. The rule here: when T-DEED reports a SHOT and
its own GOAL score reaches GOAL_MIN within ±1 s, suggest GOAL. On 436 labeled GAR clips this turns
9 of 23 goals from wrong into right, at the cost of 2 non-scoring shots (reports/gar_relabel_v1).

A learned re-labeler over all 12 scores scored higher on those short clips but failed on
continuous match footage (it called every pass a FREE KICK), so the app uses only this rule. The
suggestion is a second opinion for the reviewer; T-DEED's own label is never changed.
"""
from __future__ import annotations

import numpy as np

CLASSES = ["PASS", "DRIVE", "HEADER", "HIGH PASS", "OUT", "CROSS", "THROW IN", "SHOT",
           "BALL PLAYER BLOCK", "PLAYER SUCCESSFUL TACKLE", "FREE KICK", "GOAL"]  # = tdeed_runner.CLASSES
WINDOW_S = 1.0    # seconds either side of the event searched for the GOAL score
GOAL_MIN = 0.03   # T-DEED GOAL score that turns a SHOT into a GOAL suggestion


def peak_scores(scores: np.ndarray, frame: int, fps: float, half_s: float = WINDOW_S) -> np.ndarray:
    """Peak score of each of the 12 classes within ±half_s of `frame`.

    scores: (N, 1 + 12) per-frame probabilities (column 0 = background), as tdeed_runner returns.
    """
    h = int(round(half_s * fps))
    lo, hi = max(0, frame - h), min(len(scores), frame + h + 1)
    return scores[lo:hi, 1:].max(axis=0) if hi > lo else np.zeros(scores.shape[1] - 1)


def suggest(scores: np.ndarray, labels: list[str], seconds: list[float], fps: float) -> list[str]:
    """One suggestion per event: "GOAL (goal score 0.16)" or ""."""
    goal = CLASSES.index("GOAL")
    out = []
    for label, s in zip(labels, seconds):
        g = peak_scores(scores, int(round(s * fps)), fps)[goal] if label == "SHOT" else 0.0
        out.append(f"GOAL (goal score {g:.2f})" if g >= GOAL_MIN else "")
    return out
