"""Compare ways to turn T-DEED's labels into SoccerNet-GAR labels, from saved scores (CPU only).

Input is the per-frame score dump from notebooks/experiments/tdeed_gar_analysis.ipynb (part A): scores.npz
(one (60, 13) array per GAR clip) and labels.csv (id, label, action_offset_s), plus the GAR
annotations for each clip's match id.

Methods, all measured leave-one-match-out (train on 8 of the 9 validation matches, score the 9th):
  - T-DEED's top class (gar_eval_v1)
  - per-class thresholds: one score offset per class, fit on the training matches
  - goal rule (used in the app, app/relabel.py): SHOT -> GOAL when T-DEED's GOAL score >= GOAL_MIN
  - learned re-labeler: logistic regression on the log of all 12 peak scores, regularization chosen
    inside each training fold. Best on these clips, but it failed on continuous footage, so the
    app does not use it (see reports/gar_relabel_v1/README.md).

Usage:
  python scripts/evaluate_gar_relabel.py --dump gar_analysis_results/gar_dump \\
      --annotations ../sn-gar-2027/data/annotations_valid.json
Writes reports/gar_relabel_v1/.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, recall_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "app"))
import relabel  # noqa: E402

CLASSES = relabel.CLASSES
GAR = [c for c in CLASSES if c not in ("DRIVE", "BALL PLAYER BLOCK")]
GI = [CLASSES.index(c) for c in GAR]
FPS = 12.5                     # tdeed_runner.SAMPLED_FPS
C_GRID = (0.03, 0.1, 0.3, 1.0, 3.0)
GOAL_GRID = (0.005, 0.01, 0.02, 0.03, 0.05, 0.1)


def load(dump: Path, annotations: Path):
    z = np.load(dump / "scores.npz")
    lab = pd.read_csv(dump / "labels.csv")
    game = {s["id"]: s["metadata"]["game_id"] for s in json.load(open(annotations))["data"]}
    P = np.stack([relabel.peak_scores(z[i], int(round(o * FPS)), FPS) for i, o in zip(lab.id, lab.action_offset_s)])
    return P, lab.label.to_numpy(), lab.id.map(game).to_numpy()


def top_class(P):
    return np.array(GAR)[P[:, GI].argmax(1)]


def goal_rule(P, t=relabel.GOAL_MIN):
    pred = top_class(P)
    pred[(pred == "SHOT") & (P[:, CLASSES.index("GOAL")] >= t)] = "GOAL"
    return pred


def thresholds(P, y, g):
    X, grid = np.log(P + 1e-4), np.linspace(-4, 4, 41)

    def fit(Xt, yt):
        b = np.zeros(len(GI))
        for _ in range(3):
            for k in range(len(GI)):
                def score(v):
                    b2 = b.copy(); b2[k] = v
                    return balanced_accuracy_score(yt, np.array(GAR)[(Xt[:, GI] + b2).argmax(1)])
                b[k] = max(grid, key=score)
        return b

    pred = np.empty(len(y), dtype=object)
    for tr, te in LeaveOneGroupOut().split(X, y, g):
        pred[te] = np.array(GAR)[(X[te][:, GI] + fit(X[tr], y[tr])).argmax(1)]
    return pred


def learned(P, y, g):
    X = np.log(P + 1e-4)
    model = lambda C: make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=5000))

    def logo(Xs, ys, gs, C):
        pred = np.empty(len(ys), dtype=object)
        for tr, te in LeaveOneGroupOut().split(Xs, ys, gs):
            pred[te] = model(C).fit(Xs[tr], ys[tr]).predict(Xs[te])
        return pred

    pred = np.empty(len(y), dtype=object)
    for tr, te in LeaveOneGroupOut().split(X, y, g):
        C = max(C_GRID, key=lambda C: balanced_accuracy_score(y[tr], logo(X[tr], y[tr], g[tr], C)))
        pred[te] = model(C).fit(X[tr], y[tr]).predict(X[te])
    return pred


def summarize(name, y, pred):
    rec = recall_score(y, pred, labels=GAR, average=None, zero_division=0)
    return {"method": name, "balanced_accuracy": round(balanced_accuracy_score(y, pred), 4),
            "accuracy": round(float(np.mean(pred == y)), 4), **{c: round(r, 3) for c, r in zip(GAR, rec)}}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dump", type=Path, required=True, help="folder with scores.npz and labels.csv")
    ap.add_argument("--annotations", type=Path, required=True, help="GAR annotations_valid.json (match ids)")
    ap.add_argument("--out", type=Path, default=REPO / "reports" / "gar_relabel_v1")
    a = ap.parse_args()

    P, y, g = load(a.dump, a.annotations)
    preds = {"T-DEED top class (v1)": top_class(P),
             "per-class thresholds": thresholds(P, y, g),
             f"goal rule (app, GOAL score >= {relabel.GOAL_MIN})": goal_rule(P),
             "learned re-labeler (not used)": learned(P, y, g)}
    table = pd.DataFrame([summarize(n, y, p) for n, p in preds.items()])
    print(table[["method", "balanced_accuracy", "accuracy", "SHOT", "GOAL"]].to_string(index=False))

    goal = P[:, CLASSES.index("GOAL")]
    shot = top_class(P) == "SHOT"
    sweep = pd.DataFrame([{"goal_score_min": t, "suggestions": int((shot & (goal >= t)).sum()),
                           "right": int((shot & (goal >= t) & (y == "GOAL")).sum()),
                           "wrong": int((shot & (goal >= t) & (y != "GOAL")).sum()),
                           "goals_total": int((y == "GOAL").sum())} for t in GOAL_GRID])
    print(sweep.to_string(index=False))

    a.out.mkdir(parents=True, exist_ok=True)
    for old in ("coefficients.csv", "confusion.csv", "per_match.csv", "event_check.csv"):
        (a.out / old).unlink(missing_ok=True)
    table.to_csv(a.out / "comparison.csv", index=False)
    sweep.to_csv(a.out / "goal_rule_sweep.csv", index=False)
    (a.out / "metrics.json").write_text(json.dumps({
        "clips": len(y), "matches": len(set(g)), "evaluation": "leave-one-match-out",
        "balanced_accuracy": dict(zip(table.method, table.balanced_accuracy)),
        "goal_rule": sweep[sweep.goal_score_min == relabel.GOAL_MIN].iloc[0].to_dict()}, indent=2, default=int))


if __name__ == "__main__":
    main()
