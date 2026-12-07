# From T-DEED labels to GAR labels: a goal rule, and a learned model that did not transfer

Follow-up to [gar_eval_v1](../gar_eval_v1/README.md) and the [error analysis](../gar_error_analysis/README.md). The error analysis found that part of T-DEED's error on SoccerNet-GAR is naming. GAR labels a scoring shot GOAL, while T-DEED labels it SHOT and gives its own GOAL class only a small score. A plain rename cannot fix this, because T-DEED's SHOT covers both scoring and non-scoring shots. So the question is whether T-DEED's *other* scores can tell them apart.

All numbers are leave-one-match-out on the same 436 clips from 9 World Cup 2022 matches. Reproduce with `python scripts/evaluate_gar_relabel.py --dump <gar_dump> --annotations ../sn-gar-2027/data/annotations_valid.json` (CPU, about a minute).

## Results on the 436 clips

| Method | Balanced accuracy | SHOT recall | GOAL recall |
|---|---|---|---|
| T-DEED top class (v1) | 37.6% | 0.74 | 0.00 |
| Per-class thresholds | 44.3% | 0.66 | 0.57 |
| **Goal rule (used in the app)** | **41.3%** | **0.72** | **0.39** |
| Learned re-labeler (not used) | 59.7% | 0.62 | 0.74 |

**Goal rule:** if T-DEED reports SHOT and its own GOAL score reaches 0.03 within ±1 s, suggest GOAL ([`app/relabel.py`](../../app/relabel.py)). The cutoff trades how many goals are found against how many shots are wrongly called goals ([goal_rule_sweep.csv](goal_rule_sweep.csv)):

| GOAL score ≥ | Suggestions | Right | Wrong |
|---|---|---|---|
| 0.01 | 30 | 16 | 14 |
| 0.02 | 15 | 10 | 5 |
| **0.03** | **11** | **9** | **2** |
| 0.05 | 5 | 5 | 0 |

The cutoff of 0.03 was picked from this table, to keep wrong suggestions rare. It finds 9 of the 23 goals.

**Learned re-labeler:** a logistic regression on the log of all 12 peak scores, with regularization chosen inside each training fold. On these clips it scores much higher, and it also recovers free kicks (0.70) and tackles (0.52).

## The learned model failed on continuous footage

We then ran the app on a real 23-second stretch of England vs Wales (`gar_goal_demo_2`, built by `scripts/make_demo_videos.py`, with its GAR answer key). The video contains five passes, a tackle, a cross, a goal and an out.

| Moment (answer key) | T-DEED | Learned re-labeler | Goal rule |
|---|---|---|---|
| 5 passes | PASS ✓ | FREE KICK ✗ (all five, 60–99% sure) | no suggestion ✓ |
| Tackle | DRIVE ✗ | FREE KICK ✗ | no suggestion |
| Cross | DRIVE ✗ | GOAL ✗ | no suggestion |
| **Goal** | SHOT | **GOAL ✓** | **GOAL ✓** (GOAL score 0.16) |
| Out | OUT ✓ | none ✓ | none ✓ |

The learned model saw only 4.8 s clips padded with blank frames, and T-DEED's scores in continuous footage look different, so its decision boundaries no longer fit. The rule depends on one score that means the same thing in both settings (T-DEED's own belief that a goal happened), and it gave the one right suggestion with no wrong ones.

### All three goal demos with the goal rule (Colab T4, threshold 0.2)

| Video | GAR goal | GOAL suggestion | Other suggestions |
|---|---|---|---|
| `gar_goal_demo_1` (Korea vs Ghana, 8 s) | 5.21 s | SHOT at 3.76 s, GOAL score 0.09: same goalmouth scramble, 1.5 s before the ball goes in | none |
| `gar_goal_demo_2` (Wales vs England, 23 s) | 20.29 s | SHOT at 19.92 s, GOAL score 0.16 | none |
| `gar_goal_demo_3` (Iran vs USA, 16 s) | 12.15 s | SHOT at 12.00 s, GOAL score 0.05 | none |

Three goals, three suggestions, no false ones, across 47 s of footage and 34 detected events.

## What this means

- The app shows only the goal rule, as a **GAR suggestion** column; clicking the event pre-fills GOAL under *Relabel as*. T-DEED's label is never changed.
- Free kicks and tackles stay unsolved. T-DEED's own FREE KICK and TACKLE scores almost never rise above 0.05 at those moments, so no simple rule can find them.
- Lesson for the evaluation: a model fit on short padded clips can look strong and still fail on real footage. Anything that learns from T-DEED's scores should be trained and tested on continuous footage, for example clips stitched by `scripts/evaluate_gar_context.py` (`notebooks/experiments/tdeed_gar_context.ipynb`).

## Limits

- 23 goals in the 436 clips, so the goal-rule numbers are small counts.
- The continuous-footage check is one 23-second video with one goal; it shows the failure clearly but does not measure the rule's precision.
