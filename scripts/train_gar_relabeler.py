"""Train and evaluate the GAR re-labeler (app/relabel.py) on saved T-DEED scores.

Input is the per-frame score dump from notebooks/tdeed_gar_analysis.ipynb (part A):
scores.npz (one (60, 13) array per GAR clip) and labels.csv (id, label, action_offset_s), plus the
GAR annotations for each clip's match id. No GPU or video is needed.

Every number is measured leave-one-match-out: the model is trained on 8 of the 9 validation
matches and scored on the 9th, so no match is ever seen in training and testing. The
regularization strength is chosen inside each training fold (nested), so the headline score is
not tuned on the clips it is reported on.

Usage:
  python scripts/train_gar_relabeler.py --dump gar_analysis_results/gar_dump \\
      --annotations ../sn-gar-2027/data/annotations_valid.json
Writes app/models/gar_relabeler.json and reports/gar_relabel_v1/.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, recall_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "app"))
import relabel  # noqa: E402

CLASSES = ["PASS", "DRIVE", "HEADER", "HIGH PASS", "OUT", "CROSS", "THROW IN", "SHOT",
           "BALL PLAYER BLOCK", "PLAYER SUCCESSFUL TACKLE", "FREE KICK", "GOAL"]  # = tdeed_runner.CLASSES
GAR = [c for c in CLASSES if c not in ("DRIVE", "BALL PLAYER BLOCK")]
FPS = 12.5                     # tdeed_runner.SAMPLED_FPS
C_GRID = (0.03, 0.1, 0.3, 1.0, 3.0)


def load(dump: Path, annotations: Path):
    z = np.load(dump / "scores.npz")
    lab = pd.read_csv(dump / "labels.csv")
    game = {s["id"]: s["metadata"]["game_id"] for s in json.load(open(annotations))["data"]}
    lab["game"] = lab["id"].map(game)
    X = np.stack([relabel.features(z[i], int(round(o * FPS)), FPS) for i, o in zip(lab.id, lab.action_offset_s)])
    return X, lab.label.to_numpy(), lab.game.to_numpy()


def model(C: float):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=5000))


def logo_predict(X, y, g, make) -> np.ndarray:
    pred = np.empty(len(y), dtype=object)
    for tr, te in LeaveOneGroupOut().split(X, y, g):
        pred[te] = make().fit(X[tr], y[tr]).predict(X[te])
    return pred


def pick_C(X, y, g) -> float:
    return max(C_GRID, key=lambda C: balanced_accuracy_score(y, logo_predict(X, y, g, lambda: model(C))))


def nested_predict(X, y, g):
    pred, chosen = np.empty(len(y), dtype=object), []
    for tr, te in LeaveOneGroupOut().split(X, y, g):
        C = pick_C(X[tr], y[tr], g[tr])
        chosen.append(C)
        pred[te] = model(C).fit(X[tr], y[tr]).predict(X[te])
    return pred, chosen


def threshold_predict(X, y, g):
    """Per-class thresholds: an additive offset per class on the log scores, fit per fold."""
    gi = [CLASSES.index(c) for c in GAR]
    grid = np.linspace(-4, 4, 41)

    def fit(Xt, yt):
        b = np.zeros(len(gi))
        for _ in range(3):
            for k in range(len(gi)):
                def score(v):
                    b2 = b.copy(); b2[k] = v
                    return balanced_accuracy_score(yt, np.array(GAR)[(Xt[:, gi] + b2).argmax(1)])
                b[k] = max(grid, key=score)
        return b

    pred = np.empty(len(y), dtype=object)
    for tr, te in LeaveOneGroupOut().split(X, y, g):
        b = fit(X[tr], y[tr])
        pred[te] = np.array(GAR)[(X[te][:, gi] + b).argmax(1)]
    return pred


def event_check(z, lab, X, y, g, C: float) -> pd.DataFrame:
    """Suggestions on detected events, as the app makes them.

    The clips' score tracks are laid end to end (one 4.8 s clip after another), T-DEED's own event
    detection runs over the result, and each detected event within 1 s of a clip's labeled action
    gets that action as its true label. Each match is scored by a model trained on the others.
    Rows: how often the suggestion and T-DEED are right when they disagree, by minimum probability.
    """
    import tdeed_runner as tr  # needs torch, like the app
    S = np.concatenate([z[i] for i in lab.id])
    ev = pd.DataFrame(tr.extract_events(S, tr.DEFAULT_THRESHOLD, tr.GAR_CLASSES))
    n = z[lab.id.iloc[0]].shape[0]
    clip = (ev.seconds * FPS // n).astype(int).to_numpy()
    true_t = clip * n / FPS + lab.action_offset_s.to_numpy()[clip]
    ev["truth"] = np.where(abs(ev.seconds - true_t) <= 1.0, y[clip], "")
    F = np.stack([relabel.features(S, int(round(s * FPS)), FPS) for s in ev.seconds])
    sug, prob = np.empty(len(ev), dtype=object), np.zeros(len(ev))
    for m in sorted(set(g)):
        k = g[clip] == m
        fit = model(C).fit(X[g != m], y[g != m])
        P = fit.predict_proba(F[k])
        sug[k], prob[k] = fit.classes_[P.argmax(1)], P.max(1)
    ev["suggestion"], ev["p"] = sug, prob
    real = ev[ev.truth != ""]
    rows = [{"min_probability": "events at a labeled action", "events": len(real),
             "suggestion_right": round(float((real.suggestion == real.truth).mean()), 3),
             "tdeed_right": round(float((real.label == real.truth).mean()), 3)}]
    for t in (0.0, 0.5, relabel.MIN_PROB, 0.7, 0.8, 0.9):
        d = real[(real.suggestion != real.label) & (real.p >= t)]
        rows.append({"min_probability": t, "events": len(d),
                     "suggestion_right": round(float((d.suggestion == d.truth).mean()), 3),
                     "tdeed_right": round(float((d.label == d.truth).mean()), 3)})
    return pd.DataFrame(rows)


def summarize(name, y, pred):
    rec = recall_score(y, pred, labels=GAR, average=None, zero_division=0)
    return {"method": name, "balanced_accuracy": round(balanced_accuracy_score(y, pred), 4),
            "accuracy": round(float(np.mean(pred == y)), 4), **{c: round(r, 3) for c, r in zip(GAR, rec)}}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dump", type=Path, required=True, help="folder with scores.npz and labels.csv")
    ap.add_argument("--annotations", type=Path, required=True, help="GAR annotations_valid.json (match ids)")
    ap.add_argument("--out", type=Path, default=REPO / "reports" / "gar_relabel_v1")
    ap.add_argument("--model-out", type=Path, default=relabel.MODEL_PATH)
    a = ap.parse_args()

    X, y, g = load(a.dump, a.annotations)
    z, lab = np.load(a.dump / "scores.npz"), pd.read_csv(a.dump / "labels.csv")
    gi = [CLASSES.index(c) for c in GAR]
    base = np.array(GAR)[X[:, gi].argmax(1)]
    thr = threshold_predict(X, y, g)
    nested, chosen = nested_predict(X, y, g)
    print(f"{len(y)} clips, {len(set(g))} matches; C chosen per fold: {chosen}")

    rows = [summarize("T-DEED top class (v1)", y, base),
            summarize("per-class thresholds", y, thr),
            summarize("re-labeler (logistic regression)", y, nested)]
    table = pd.DataFrame(rows)
    print(table[["method", "balanced_accuracy", "accuracy"]].to_string(index=False))

    rng = np.random.default_rng(0)
    gain = []
    for _ in range(2000):
        i = rng.integers(0, len(y), len(y))
        gain.append(balanced_accuracy_score(y[i], nested[i]) - balanced_accuracy_score(y[i], base[i]))
    per_match = pd.DataFrame([{"match": int(m), "clips": int((g == m).sum()),
                               "v1": round(balanced_accuracy_score(y[g == m], base[g == m]), 3),
                               "relabeler": round(balanced_accuracy_score(y[g == m], nested[g == m]), 3)}
                              for m in sorted(set(g))])

    # Final model: all clips, C chosen by leave-one-match-out on all clips.
    C = pick_C(X, y, g)
    final = model(C).fit(X, y)
    sc, lr = final[0], final[-1]
    a.model_out.parent.mkdir(parents=True, exist_ok=True)
    a.model_out.write_text(json.dumps({
        "about": "GAR re-labeler for T-DEED scores; see app/relabel.py and reports/gar_relabel_v1",
        "features": [f"log peak {c} within ±{relabel.WINDOW_S:g} s" for c in CLASSES],
        "window_s": relabel.WINDOW_S, "eps": relabel.EPS, "C": C, "trained_on": f"{len(y)} SoccerNet-GAR valid clips",
        "classes": list(lr.classes_), "mean": sc.mean_.tolist(), "scale": sc.scale_.tolist(),
        "coef": lr.coef_.tolist(), "intercept": lr.intercept_.tolist()}, indent=1))

    a.out.mkdir(parents=True, exist_ok=True)
    table.to_csv(a.out / "comparison.csv", index=False)
    per_match.to_csv(a.out / "per_match.csv", index=False)
    pd.DataFrame(confusion_matrix(y, nested, labels=GAR), index=GAR, columns=GAR).to_csv(a.out / "confusion.csv")
    coef = pd.DataFrame(lr.coef_, index=lr.classes_, columns=CLASSES).round(3)
    coef.to_csv(a.out / "coefficients.csv")
    metrics = {"clips": len(y), "matches": len(set(g)), "evaluation": "leave-one-match-out, nested choice of C",
               "C_per_fold": chosen, "C_final": C,
               "balanced_accuracy": {r["method"]: r["balanced_accuracy"] for r in rows},
               "gain_vs_v1_95ci": [round(float(v), 3) for v in np.percentile(gain, [2.5, 97.5])],
               "matches_improved": int((per_match.relabeler > per_match.v1).sum())}
    try:
        check = event_check(z, lab, X, y, g, C)
        check.to_csv(a.out / "event_check.csv", index=False)
        print("Event check (suggestion vs T-DEED when they disagree):")
        print(check.to_string(index=False))
        metrics["event_check_at_min_prob"] = check[check.min_probability == relabel.MIN_PROB].iloc[0].to_dict()
    except ImportError as e:
        print(f"Skipping event check ({e}); run it where the app's dependencies are installed.")
    (a.out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))
    print("Top features per class:")
    for c in GAR:
        top = coef.loc[c].sort_values(ascending=False)
        print(f"  {c:26s} + {', '.join(top.index[:3])} | - {', '.join(top.index[-2:])}")


if __name__ == "__main__":
    main()
