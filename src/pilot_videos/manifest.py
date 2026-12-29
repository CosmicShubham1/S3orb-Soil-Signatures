"""Write data/raw/videos/pilot_2026-12-13/MANIFEST.csv for the 4-soil pilot videos (read-only copies).

Duration = time of the last decodable frame + one mean frame interval. The last frames are found by seeking close to
the end (OpenCV 4.6 reports time 0 for the very last frame, so the largest non-zero timestamp is used).
fps_mean = (frames - 1) / last frame time; phone video may be variable frame rate, so fps_container is the nominal value.
SHA-256 is computed on both the original (soil-test/) and the copy; they must match.
    python -m src.pilot_videos.manifest
"""
import hashlib
from datetime import datetime
from pathlib import Path

import cv2
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data/raw/videos/pilot_2026-12-13"
ORIG = ROOT / "soil-test"
SETUP = "20 g dry soil, 5 mL water, 3.2 cm soil column, 2.5 cm glass tube; one tube per video; phone fixed in landscape"


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


rows = []
for n in (1, 2, 3, 4):
    p = RAW / f"soil-test-{n}.mp4"
    cap = cv2.VideoCapture(str(p))
    nf = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); fps = cap.get(cv2.CAP_PROP_FPS)
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(nf - 60, 0))
    last = 0.0
    while True:
        ok, _ = cap.read()
        if not ok:
            break
        last = max(last, cap.get(cv2.CAP_PROP_POS_MSEC) / 1000)
    cap.release()
    fps_mean = (nf - 1) / last
    s_copy, s_orig = sha256(p), sha256(ORIG / p.name)
    assert s_copy == s_orig, f"copy differs from original: {p.name}"
    rows.append({"file": p.name, "original_path": f"soil-test/{p.name}", "size_bytes": p.stat().st_size, "sha256": s_copy,
                 "sha256_matches_original": s_copy == s_orig, "duration_s": round(last + 1 / fps_mean, 2),
                 "frames": nf, "fps_container": round(fps, 3), "fps_mean": round(fps_mean, 3), "width": w, "height": h,
                 "recorded_file_time": datetime.fromtimestamp((ORIG / p.name).stat().st_mtime).isoformat(timespec="seconds"),
                 "setup": SETUP, "soil_identity": "unknown (assigned randomly; inferred later from the video, not verified)",
                 "copied": "2026-12-13, byte copy (cp -p), not trimmed or re-encoded"})
pd.DataFrame(rows).to_csv(RAW / "MANIFEST.csv", index=False)
print(pd.DataFrame(rows)[["file", "duration_s", "frames", "fps_container", "fps_mean", "width", "height", "sha256_matches_original"]].to_string())
