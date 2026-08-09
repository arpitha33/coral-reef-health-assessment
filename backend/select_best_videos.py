#!/usr/bin/env python3
"""
Search project video candidates, run the real inference pipeline on each, and
pick the single best representative video per class (Healthy/Bleached/Dead).

Writes progress incrementally to /tmp/video_selection_results.json so it can
be monitored while running in the background.
"""
import json
import time
import traceback
from pathlib import Path

from pipeline import run_pipeline

REPO = Path(__file__).resolve().parents[1]
OUT_JSON = Path("/tmp/video_selection_results.json")

CANDIDATES = {
    "Healthy": [
        REPO / "data/raw/VIDEO/demo_clips/demo_healthy_video29.mp4",
        REPO / "data/raw/VIDEO/demo_clips/demo_healthy_video75.mp4",
        REPO / "backend/test_healthy_video8.mp4",
        REPO / "data/raw/VIDEO/stock_healthy1_raw.mp4",
        REPO / "data/raw/VIDEO/yt_healthy1_raw.mp4",
    ],
    "Bleached": [
        REPO / "data/raw/VIDEO/demo_clips/demo_bleached_video107.mp4",
        REPO / "data/raw/VIDEO/bleached_yt/bleached1_trimmed.mp4",
        REPO / "data/raw/VIDEO/bleached_yt/bleached2_trimmed.mp4",
        REPO / "data/raw/VIDEO/bleached_yt/bleached3_trimmed.mp4",
    ],
    "Dead": [
        REPO / "data/raw/VIDEO/demo_clips/demo_dead_video88.mp4",
        REPO / "backend/demo videos/test_dead.mp4",
        REPO / "data/raw/VIDEO/dead_yt/dead1_trimmed.mp4",
        REPO / "data/raw/VIDEO/dead_yt/dead2_trimmed.mp4",
        REPO / "data/raw/VIDEO/dead_yt/dead3_trimmed.mp4",
        REPO / "data/raw/VIDEO/dead_yt/dead4_trimmed.mp4",
    ],
}


def run_one(path: Path):
    t0 = time.time()
    try:
        result = run_pipeline(str(path))
        elapsed = time.time() - t0
        track_summaries = result.get("track_summaries") or []
        det_confs = [t["avg_detection_confidence"] for t in track_summaries if t.get("avg_detection_confidence") is not None]
        avg_det_conf = sum(det_confs) / len(det_confs) if det_confs else None
        return {
            "filename": path.name,
            "path": str(path),
            "ok": True,
            "predicted_class": result.get("predicted_class"),
            "confidence": result.get("confidence"),
            "margin": result.get("confidence_margin"),
            "tracks_analyzed": result.get("tracks_analyzed"),
            "avg_detection_confidence": avg_det_conf,
            "eigencam_present": bool(result.get("eigencam_heatmap_base64")),
            "low_confidence": result.get("low_confidence"),
            "elapsed_s": round(elapsed, 1),
            "error": None,
        }
    except Exception as e:
        return {
            "filename": path.name,
            "path": str(path),
            "ok": False,
            "predicted_class": None,
            "confidence": None,
            "margin": None,
            "tracks_analyzed": None,
            "avg_detection_confidence": None,
            "eigencam_present": False,
            "low_confidence": None,
            "elapsed_s": round(time.time() - t0, 1),
            "error": f"{type(e).__name__}: {e}",
        }


def main():
    all_results = {}
    for target_class, paths in CANDIDATES.items():
        all_results[target_class] = []
        for path in paths:
            if not path.is_file():
                all_results[target_class].append({
                    "filename": path.name, "path": str(path), "ok": False,
                    "error": "file not found",
                })
                OUT_JSON.write_text(json.dumps(all_results, indent=2))
                continue
            print(f"[{target_class}] running {path.name} ...", flush=True)
            r = run_one(path)
            all_results[target_class].append(r)
            OUT_JSON.write_text(json.dumps(all_results, indent=2))
            print(f"  -> {r.get('predicted_class')} conf={r.get('confidence')} "
                  f"tracks={r.get('tracks_analyzed')} elapsed={r.get('elapsed_s')}s "
                  f"error={r.get('error')}", flush=True)

    print("\nDONE. Results written to", OUT_JSON, flush=True)


if __name__ == "__main__":
    main()
