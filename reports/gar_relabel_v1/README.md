# GAR re-labeler: better labels from T-DEED's own scores

Follow-up to [gar_eval_v1](../gar_eval_v1/README.md) and the [error analysis](../gar_error_analysis/README.md). The error analysis found that many of T-DEED's mistakes on SoccerNet-GAR are naming differences (a scoring shot is SHOT in T-DEED and GOAL in GAR), and that even for tackles, which T-DEED never reports, its scores still move a little. This experiment checks whether a small model on top of T-DEED's scores can turn those signals into GAR labels, without retraining T-DEED and without a GPU.

## Method

- **Input:** for each clip, T-DEED's peak score for each of its 12 classes within ±1 s of the labeled action, on a log scale. A log scale keeps tiny scores (a tackle at 0.01 versus 0.001) informative.
- **Model:** multinomial logistic regression with class-balanced weights: 12 numbers in, one score per GAR class out. Each coefficient says how much a T-DEED score pushes toward a GAR label ([coefficients.csv](coefficients.csv)).
- **Data:** the same 436 labeled clips from 9 World Cup 2022 matches as gar_eval_v1, scored by `notebooks/tdeed_gar_analysis.ipynb` (part A).
- **Evaluation:** leave-one-match-out. The model never sees the match it is scored on. Regularization is chosen inside each training fold (nested), so the headline number is not tuned on the clips it reports.
- **Comparison:** T-DEED's top class (v1), and per-class thresholds (one score offset per class, also fit per fold).

Reproduce with `python scripts/train_gar_relabeler.py --dump <gar_dump> --annotations ../sn-gar-2027/data/annotations_valid.json`. It runs in about a minute on a laptop CPU.

## Results

| Method | Balanced accuracy | Accuracy |
|---|---|---|
| T-DEED top class (v1) | 37.6% | 43.1% |
| Per-class thresholds | 44.3% | 47.3% |
| **Re-labeler** | **59.7%** | **61.9%** |

- The gain over v1 is 17–27 points (95% bootstrap interval), and every one of the 9 matches improves ([per_match.csv](per_match.csv)).
- Thresholds alone help little, because T-DEED's scores for tackles and free kicks are rarely the highest even after shifting.

Recall per class ([comparison.csv](comparison.csv)):

| Class | v1 | Re-labeler |
|---|---|---|
| PASS | 0.86 | 0.52 |
| HEADER | 0.50 | 0.40 |
| HIGH PASS | 0.00 | 0.23 |
| OUT | 0.76 | 0.82 |
| CROSS | 0.30 | 0.68 |
| THROW IN | 0.60 | 0.74 |
| SHOT | 0.74 | 0.62 |
| TACKLE | 0.00 | 0.52 |
| FREE KICK | 0.00 | 0.70 |
| GOAL | 0.00 | 0.74 |

The re-labeler trades some PASS and SHOT recall for four classes that v1 never got right. What it learned is readable from the coefficients:

- **Goal:** T-DEED's GOAL score (low, but present) together with SHOT.
- **Free kick:** FREE KICK and HIGH PASS scores, plus a TACKLE score nearby, which fits a foul followed by a set piece.
- **Tackle:** a small TACKLE score together with HEADER and BALL PLAYER BLOCK scores, i.e. a contested ball.

## In the app: a second opinion, not a replacement

The model was trained on class-balanced clips, while real matches are mostly passes. So the app keeps T-DEED's label and shows the re-labeler only as a **GAR suggestion** column, when the two disagree and the re-labeler is at least 60% sure. Clicking the event pre-fills the suggestion under *Relabel as*, so accepting it is one click.

To check that threshold, [event_check.csv](event_check.csv) runs the pipeline the way the app does. The clip scores are laid end to end, T-DEED's event detection runs over them, and each detected event within 1 s of a labeled action gets that action as its true label. Each match is scored by a model trained on the others.

| Detected events at a labeled action (150) | Right |
|---|---|
| T-DEED's label | 72% |
| Re-labeler's label | 81% |

| When they disagree and the suggestion is ≥ 60% sure (33 events) | Right |
|---|---|
| T-DEED's label | 18% |
| GAR suggestion | 70% |

Most wrong suggestions are GOAL on a shot or cross that did not score (11 of the 23 disagreeing GOAL suggestions before the 60% cutoff): the balanced training makes goals look more common than they are.

## Limits

- 436 clips is small. The numbers move by a few points with the regularization choice; the leave-one-match-out design keeps them honest but not precise.
- All clips are World Cup broadcasts. On other footage (amateur matches, other camera angles) T-DEED's scores shift, and the re-labeler would need new labeled examples.
- The event check uses clips laid end to end, not true continuous match footage. The padding vs. context experiment (`notebooks/tdeed_gar_context.ipynb`) is still needed to confirm the numbers on stitched footage.
- More training data would help most: scoring a few thousand GAR training clips on a Colab GPU with `notebooks/tdeed_gar_analysis.ipynb` and re-running this script would replace the 436 clips with a proper training set.
