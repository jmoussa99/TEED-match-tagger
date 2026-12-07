"""Build short continuous demo videos around chosen SoccerNet-GAR actions (e.g. goals).

GAR clips are 4.8 s and overlap in the source match, so consecutive clips can be stitched back
into continuous footage (see scripts/evaluate_gar_context.py). This picks windows around actions
of the requested classes, downloads only the video shards it needs, stitches each window, and
writes <name>.mp4 + <name>_labels.csv (time, label of every GAR action in the window).

Usage (needs access to the gated dataset: `hf auth login` or HF_TOKEN):
  python scripts/make_demo_videos.py --annotations ../sn-gar-2027/data/annotations_valid.json \\
      --classes GOAL --n 4 --out /content/drive/MyDrive/CS496/demo_videos
  python scripts/make_demo_videos.py ... --ids valid_012078 valid_006270        # exact actions
  python scripts/make_demo_videos.py ... --shards-dir ~/sngar/valid/shards     # tars already on disk

The footage is from the gated SoccerNet-GAR dataset: keep the videos private, do not publish them.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tarfile
import tempfile
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate_gar_context as ctx  # noqa: E402

HF_REPO = "OpenSportsLab/SoccerNet-GAR"
CLIP_S = 4.8


def load_actions(annotations: Path) -> pd.DataFrame:
    data = json.load(open(annotations))["data"]
    df = pd.DataFrame([{"id": s["id"], "game": s["metadata"]["game_id"], "t": s["metadata"]["position_ms"] / 1000,
                        "label": s["labels"]["action"]["label"]} for s in data])
    return df.sort_values(["game", "t"]).reset_index(drop=True)


def runs(df: pd.DataFrame) -> list[pd.DataFrame]:
    """Groups of actions whose 4.8 s clips touch, i.e. continuous footage."""
    out, cur = [], [0]
    for i in range(1, len(df)):
        if df.game[i] == df.game[i - 1] and df.t[i] - df.t[i - 1] <= CLIP_S:
            cur.append(i)
        else:
            out.append(df.loc[cur]); cur = [i]
    out.append(df.loc[cur])
    return out


def pick_windows(df: pd.DataFrame, classes: list[str], ids: list[str], n: int, before: float, after: float):
    centres = df[df.id.isin(ids)] if ids else df[df.label.isin(classes)]
    windows = []
    for run in runs(df):
        for i in run.index.intersection(centres.index):
            w = run[(run.t >= df.t[i] - before) & (run.t <= df.t[i] + after)]
            windows.append({"centre": df.id[i], "label": df.label[i], "ids": list(w.id),
                            "length": w.t.max() - w.t.min() + CLIP_S, "kinds": w.label.nunique()})
    windows.sort(key=lambda w: (w["length"] >= 15, w["kinds"], w["length"]), reverse=True)  # prefer >= 15 s, then variety
    chosen, used = [], set()
    for w in windows:                            # skip windows overlapping one already chosen
        if not used.intersection(w["ids"]):
            chosen.append(w); used.update(w["ids"])
        if len(chosen) == n:
            break
    return chosen


def fetch_clips(ids: set[str], manifest: pd.DataFrame, split: str, shards_dir: Path | None, clips_dir: Path):
    """Extract clip_*.mp4 + clip_*.json for the given ids, one shard at a time."""
    rows = manifest[manifest.sample_id.isin(ids) & (manifest.status == "ok")]
    for shard, part in rows.groupby("shard_name"):
        keys = {m.split(".")[0] for m in part.wds_member}
        local = shards_dir / shard if shards_dir else None
        downloaded = None
        if local and local.is_file():
            tar_path = local
        else:
            from huggingface_hub import hf_hub_download
            tmp = Path(tempfile.mkdtemp(prefix="gar_shard_"))
            tar_path = downloaded = Path(hf_hub_download(HF_REPO, f"{split}/shards/{shard}", repo_type="dataset",
                                                         revision="videos", local_dir=tmp))
        pending = {}
        with tarfile.open(tar_path) as tf:
            for mem in tf:
                key, ext = mem.name.split(".", 1)
                if key not in keys:
                    continue
                data = tf.extractfile(mem).read()
                if ext == "json":
                    name = Path(json.loads(data)["inputs"][0]["path"]).stem
                    (clips_dir / f"{name}.json").write_bytes(data)
                    if key in pending:
                        (clips_dir / f"{name}.mp4").write_bytes(pending.pop(key))
                    else:
                        pending[key] = name
                elif isinstance(pending.get(key), str):
                    (clips_dir / f"{pending.pop(key)}.mp4").write_bytes(data)
                else:
                    pending[key] = data
        if downloaded:
            os.remove(downloaded)
        print(f"  {shard}: {len(part)} clips", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--annotations", type=Path, required=True, help="GAR annotations_<split>.json")
    ap.add_argument("--split", default="valid", choices=["train", "valid", "test"])
    ap.add_argument("--classes", nargs="+", default=["GOAL"], help="centre windows on these actions")
    ap.add_argument("--ids", nargs="*", default=[], help="centre windows on these exact GAR ids instead")
    ap.add_argument("--n", type=int, default=4, help="number of videos")
    ap.add_argument("--before", type=float, default=18.0, help="seconds of play before the action")
    ap.add_argument("--after", type=float, default=12.0, help="seconds after the action")
    ap.add_argument("--manifest", type=Path, help="<split>/shard_manifest.parquet (downloaded if omitted)")
    ap.add_argument("--shards-dir", type=Path, help="folder with already downloaded <split> shard tars")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--prefix", default="gar_goal_demo")
    a = ap.parse_args()

    df = load_actions(a.annotations)
    wins = pick_windows(df, a.classes, a.ids, a.n, a.before, a.after)
    if not wins:
        sys.exit("No matching actions found.")
    for k, w in enumerate(wins, 1):
        kinds = df[df.id.isin(w["ids"])].label.value_counts().to_dict()
        print(f"{k}. around {w['centre']} ({w['label']}): {w['length']:.1f} s, {kinds}")

    if a.manifest is None:
        from huggingface_hub import hf_hub_download
        a.manifest = Path(hf_hub_download(HF_REPO, f"{a.split}/shard_manifest.parquet", repo_type="dataset",
                                          revision="videos"))
    manifest = pd.read_parquet(a.manifest)
    clips_dir = Path(tempfile.mkdtemp(prefix="gar_clips_"))
    print("Fetching clips:")
    fetch_clips({i for w in wins for i in w["ids"]}, manifest, a.split, a.shards_dir, clips_dir)

    clips = ctx.load_clips(clips_dir)
    a.out.mkdir(parents=True, exist_ok=True)
    for k, w in enumerate(wins, 1):
        seg = clips[clips.id.isin(w["ids"])]
        for part in ctx.find_segments(seg):        # one continuous piece expected; keep the longest
            if part.id.isin([w["centre"]]).any():
                seg = part
        name = f"{a.prefix}_{k}"
        video = a.out / f"{name}.mp4"
        first, nframes = ctx.stitch(seg, video)
        rows = []
        for r in seg.sort_values("start_frame").itertuples():
            t = (r.start_frame - first) / ctx.SOURCE_FPS + r.action_offset_s
            rows.append({"time": f"{int(t // 60):02d}:{t % 60:05.2f}", "seconds": round(t, 2),
                         "label": r.label, "gar_id": r.id})
        pd.DataFrame(rows).to_csv(a.out / f"{name}_labels.csv", index=False)
        ok = ctx.count_frames(video) == nframes
        print(f"{video.name}: {nframes / ctx.SOURCE_FPS:.1f} s, {len(rows)} labeled actions, frames ok: {ok}")


if __name__ == "__main__":
    main()
