"""Stage 1 of the pilot tube-video pipeline: decode each video once and save a space-time strip.

Reads the read-only copies in data/raw/videos/pilot_2026-12-13/ (never modified) and writes, per video,
data/processed/pilot_videos/strip_<n>.npz with
    t        frame timestamps in seconds (from the container, so variable frame rate is handled)
    rgb      mean colour of the centre strip per image row, sampled on a 0.1 s grid  [n_t, n_rows, 3] (R, G, B, 0-255)
    ref      mean RGB of a background patch (whole-frame brightness reference) on the same grid  [n_t, 3]
    y        image row numbers of the strip rows
    first    full-resolution BGR crop of the tube from the first frame (dry soil, before the pour)
Also returns duration, frame count and container fps for the MANIFEST.

Run with a Python that has OpenCV (this project used C:\\dell\\python37, Python 3.10, OpenCV 4.6.0):
    python -m src.pilot_videos.extract
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data/raw/videos/pilot_2026-12-13"
OUT = ROOT / "data/processed/pilot_videos"
GEOM = json.loads((Path(__file__).with_name("pilot_geometry.json")).read_text())
STEP = 0.1          # seconds between stored samples (10 Hz); the nearest-following frame is used for each grid point


def extract(n: int) -> dict:
    g = GEOM["videos"][str(n)]
    y0, y1 = GEOM["scan_y"]
    x0, x1 = g["strip_x"]
    rx0, rx1, ry0, ry1 = g["ref_xy"]
    cap = cv2.VideoCapture(str(RAW / f"soil-test-{n}.mp4"))
    fps_container = cap.get(cv2.CAP_PROP_FPS)
    ts, rows, refs = [], [], []
    first = None
    next_t, n_frames, last_t = 0.0, 0, 0.0
    while True:
        ok, im = cap.read()
        if not ok:
            break
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0     # presentation time of this frame
        n_frames += 1
        last_t = max(last_t, t)          # OpenCV 4.6 reports 0 for the final frame's time; keep the maximum
        if first is None:
            first = im[200:1060, g["tube_x"][0] - 40:g["tube_x"][1] + 40].copy()
        if t + 1e-9 >= next_t:                           # first frame at or after each 0.1 s grid point
            strip = im[y0:y1, x0:x1].astype(np.float32).mean(axis=1)[:, ::-1]   # BGR -> RGB
            ref = im[ry0:ry1, rx0:rx1].astype(np.float32).reshape(-1, 3).mean(0)[::-1]
            ts.append(t); rows.append(strip); refs.append(ref)
            next_t = np.floor(t / STEP + 1e-6) * STEP + STEP
    cap.release()
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f"strip_{n}.npz", t=np.array(ts), rgb=np.array(rows, np.float32),
                        ref=np.array(refs, np.float32), y=np.arange(y0, y1), first=first)
    # duration = last frame time + one mean frame interval (the last frame is shown for one interval)
    mean_dt = last_t / max(n_frames - 1, 1)
    return {"n_frames": n_frames, "duration_s": last_t + mean_dt, "last_frame_t_s": last_t,
            "fps_container": fps_container, "fps_mean": (n_frames - 1) / last_t if last_t else float("nan")}


if __name__ == "__main__":
    which = [int(a) for a in sys.argv[1:]] or [1, 2, 3, 4]
    info = {}
    for n in which:
        t0 = time.time()
        info[n] = extract(n)
        info[n]["decode_seconds"] = round(time.time() - t0, 1)
        print(n, info[n], flush=True)
    (OUT / "extract_info.json").write_text(json.dumps(info, indent=1))
