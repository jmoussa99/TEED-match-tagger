# Soccer match event tagger

A browser app that finds ball actions (passes, shots, crosses, throw-ins and more) in a soccer match video and lets you review and correct them. It uses the published [T-DEED](https://github.com/arturxe2/T-DEED) `SoccerNetBall_challenge2` checkpoint, so there is nothing to train.

## Open the app

### Option 1: Google Colab (nothing to install, free GPU)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/jmoussa99/TEED-match-tagger/blob/main/notebooks/tdeed_app_colab.ipynb)

1. Click the badge, then **Runtime → Change runtime type → T4 GPU**.
2. **Runtime → Run all**.
3. After 2–3 minutes the last cell prints `Running on public URL: https://xxxx.gradio.live`. Open that link.

You need only a Google account. The link works while the Colab tab stays open.

### Option 2: A Mac with Apple Silicon

You need Python 3.12, [uv](https://docs.astral.sh/uv/), `ffmpeg` (`brew install ffmpeg`) and about 1 GB of disk space. From the repository root:

```bash
bash scripts/setup_tdeed.sh   # once: installs the packages and downloads the model
.venv/bin/python app/ui.py    # opens the app at http://127.0.0.1:7860
```

On a MacBook Air, tagging can run out of memory and freeze the computer. Use Colab instead.

## Test it

Use any broadcast-style soccer clip (the wide TV camera view). Start with 30 to 60 seconds: on a Mac, tagging can take several times the clip's length (2 to 10 times on a 16 GB M1 Pro). For longer videos, use Colab.

1. Upload the clip, or paste its path (faster for large files), and click **Tag match**.
2. Click an event row to play a short preview. A red frame and *EVENT* flash at the tagged moment.
3. Move **Minimum confidence** or change the classes. The table updates without running the model again.
4. Look at the **GAR suggestion** column: it proposes GOAL for shots that may have scored.
5. Review the selected event with **✓ Correct**, **✗ Not an event**, or *Relabel as* and **✎ Relabel**. Add an event the model missed with **+ Add**. **Export reviewed events** saves your decisions as CSV and JSON.
6. Open **Full video** and click **Load full video** to watch the whole match. Clicking an event jumps the player to 2 s before it.

## What to expect

The app shows a **reliability** level for every class, measured on 436 labeled World Cup 2022 clips ([evaluation](reports/gar_eval_v1/README.md)):

- **Reliable:** PASS, OUT and SHOT (recall 0.74–0.86). THROW IN and HEADER are medium (0.50–0.60).
- **Not reliable:** tackles are not detected at all, and free kicks are reported as PASS ([error analysis](reports/gar_error_analysis/README.md)).
- **Goals** are reported as SHOT. The GAR suggestion finds 9 of 23 goals on those clips with 2 wrong suggestions, and 3 of 3 on continuous demo videos ([goal rule](reports/gar_relabel_v1/README.md)).

## For developers

### Command line

```bash
.venv/bin/python app/tdeed_runner.py /path/to/match.mp4                    # whole match
.venv/bin/python app/tdeed_runner.py match.mp4 --start 600 --duration 300  # a 5-minute excerpt
.venv/bin/python app/tdeed_runner.py match.mp4 --threshold 0.5             # confident events only
```

Events are written to `outputs/events/<video>_events.{json,csv}`. Per-frame scores are cached in `outputs/tdeed_cache/`, so a second run on the same file is instant.

### How it works

1. ffmpeg resamples the video to 12.5 fps and resizes it to 796×448, which matches T-DEED's training frames.
2. The model scores 100-frame clips (8 s) that overlap by 3/4, and averages the overlapping scores.
3. Each class goes through soft non-maximum suppression (12-frame window, about 1 s). Every event that remains gets a timestamp and a confidence.

This reproduces T-DEED's own `inference.py` and `util/eval.py`. The model predicts 12 classes; the **GAR 10 classes** button hides `DRIVE` and `BALL PLAYER BLOCK`, leaving the label set of the [SoccerNet 2027 Group Activity Recognition challenge](https://github.com/SoccerNet/sn-gar-2027).

### Repository layout

| Path | Contents |
| --- | --- |
| [`app/ui.py`](app/ui.py) | The app (Gradio) |
| [`app/tdeed_runner.py`](app/tdeed_runner.py) | Model loading, inference, command line |
| [`app/reliability.py`](app/reliability.py), [`app/review.py`](app/review.py), [`app/relabel.py`](app/relabel.py) | Reliability levels, review and export, GOAL suggestion |
| [`scripts/setup_tdeed.sh`](scripts/setup_tdeed.sh), [`app/patches/tdeed_mps.patch`](app/patches/tdeed_mps.patch) | Local setup; the patch lets T-DEED run on MPS or CPU |
| [`notebooks/tdeed_app_colab.ipynb`](notebooks/tdeed_app_colab.ipynb), [`scripts/launch_colab.py`](scripts/launch_colab.py) | The app on Google Colab |
| [`notebooks/make_demo_videos.ipynb`](notebooks/make_demo_videos.ipynb), [`scripts/make_demo_videos.py`](scripts/make_demo_videos.py) | Build short test videos with an answer key from SoccerNet-GAR (gated footage: keep it private) |
| [`scripts/evaluate_gar*.py`](scripts/), [`scripts/dump_gar_scores.py`](scripts/dump_gar_scores.py), [`notebooks/experiments/`](notebooks/experiments/) | Evaluation on SoccerNet-GAR clips and full-match hardware tests |
| [`reports/`](reports/) | Evaluation results and error analysis |
| `private/`, `outputs/` | T-DEED clone and results (Git-ignored) |

## Notes

- **Other footage:** T-DEED was trained on English-league broadcasts (25 fps, 720p). Other camera styles or amateur footage may score lower.
- **Timestamps:** times run from the start of the file. If one file holds both halves, the second half's times include the half-time break.
- **License:** T-DEED is GPL-3.0. It is kept as an external clone under `private/` and is not vendored into this repository.

## Citation

The model is T-DEED by Xarles et al.:

```bibtex
@inproceedings{xarles2024t,
  title={T-DEED: Temporal-Discriminability Enhancer Encoder-Decoder for Precise Event Spotting in Sports Videos},
  author={Xarles, Artur and Escalera, Sergio and Moeslund, Thomas B and Clap{\'e}s, Albert},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  pages={3410--3419},
  year={2024}
}
```
