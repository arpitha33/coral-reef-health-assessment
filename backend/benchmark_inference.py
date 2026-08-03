"""
benchmark_inference.py

Compare inference strategies without retraining models.

Runs:
  1. Synthetic stability tests (no weights required)
  2. Optional LSTM stability tests when lstm_attention_final.pt is present
  3. Optional full-video benchmarks when YOLO weights + sample videos exist

Usage:
  python benchmark_inference.py
  python benchmark_inference.py --videos /path/to/demo_clips/
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

# Allow running from backend/ or repo root
BACKEND = Path(__file__).resolve().parent
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

from inference_config import InferenceConfig
from pipeline import (
    CLASSES,
    SEQ_LEN,
    STRIDE,
    _aggregate_track_predictions,
    _classify_track,
    _frames_to_feature_window,
    _load_lstm,
    _sliding_windows,
    _smooth_track_frames,
    _track_quality_score,
    LSTM_WEIGHTS,
)


def _synthetic_noisy_track(true_class: int, n_frames: int, flip_rate: float, seed: int):
    rng = np.random.default_rng(seed)
    frames = []
    for i in range(n_frames):
        cls = true_class
        if rng.random() < flip_rate:
            cls = (true_class + 1) % 3
        conf = 0.55 + rng.random() * 0.35
        frames.append({"frame": i, "class_id": cls, "conf": round(float(conf), 4)})
    return frames


def benchmark_label_stability():
    """Measure how often majority label changes under injected detection noise."""
    flip_rates = [0.0, 0.15, 0.30]
    results = []
    for flip in flip_rates:
        raw = _synthetic_noisy_track(0, 80, flip, seed=42)
        smoothed = _smooth_track_frames(raw)
        raw_maj = max(range(3), key=lambda c: sum(1 for f in raw if f["class_id"] == c))
        sm_maj = max(range(3), key=lambda c: sum(1 for f in smoothed if f["class_id"] == c))
        results.append({
            "flip_rate_injected": flip,
            "raw_majority_class": CLASSES[raw_maj],
            "smoothed_majority_class": CLASSES[sm_maj],
            "smoothing_corrected_label": raw_maj != 0 and sm_maj == 0,
        })
    return results


def benchmark_track_selection():
    """Quality score should rank a consistent high-conf short track above noisy long track."""
    rng = np.random.default_rng(7)
    long_noisy = []
    for i in range(120):
        cls = int(rng.random() < 0.4)  # flicker
        long_noisy.append({"frame": i, "class_id": cls, "conf": 0.35})

    short_clean = [{"frame": i, "class_id": 0, "conf": 0.88} for i in range(25)]

    q_long = _track_quality_score(long_noisy)
    q_short = _track_quality_score(short_clean)
    longest_id = "coral_long" if len(long_noisy) > len(short_clean) else "coral_short"
    quality_id = "coral_short" if q_short > q_long else "coral_long"
    return {
        "long_noisy_quality": round(q_long, 4),
        "short_clean_quality": round(q_short, 4),
        "longest_wins": longest_id,
        "quality_wins": quality_id,
        "quality_beats_longest": quality_id != longest_id,
    }


def benchmark_multi_track_aggregation():
    """Simulate whether global aggregation dilutes a strong single-track signal."""
    strong = np.array([0.85, 0.10, 0.05])
    weak = np.array([0.10, 0.10, 0.80])
    tracks = [
        {"quality": 40.0, "agg_probs": strong},
        {"quality": 3.0, "agg_probs": weak},
    ]
    idx_single, conf_single, _, _ = _aggregate_track_predictions([tracks[0]])
    idx_multi, conf_multi, _, agg = _aggregate_track_predictions(tracks)
    return {
        "single_track_class": CLASSES[idx_single],
        "single_track_confidence": round(conf_single, 4),
        "multi_track_class": CLASSES[idx_multi],
        "multi_track_confidence": round(conf_multi, 4),
        "multi_track_changed_prediction": idx_single != idx_multi,
        "multi_track_probs": {CLASSES[i]: round(float(agg[i]), 4) for i in range(3)},
    }


def benchmark_lstm_paths(lstm_model):
    """Compare last-50 vs sliding-window LSTM paths on synthetic features."""
    rng = np.random.default_rng(99)
    frames = []
    for i in range(70):
        cls = 0 if i < 50 else (1 if rng.random() < 0.2 else 0)
        frames.append({"frame": i, "class_id": cls, "conf": 0.75})

    smoothed = _smooth_track_frames(frames)

    # Last-50 only (baseline)
    last_feats, last_len = _frames_to_feature_window(smoothed[-SEQ_LEN:])
    import torch
    x = torch.tensor([last_feats], dtype=torch.float32)
    lengths = torch.tensor([last_len], dtype=torch.long)
    with torch.no_grad():
        logits, _ = lstm_model(x, lengths)
        last_probs = torch.softmax(logits, dim=1)[0].cpu().numpy()
    last_idx = int(np.argmax(last_probs))

    # Sliding + weighted (candidate)
    slide_cfg = InferenceConfig(
        use_clahe=False,
        use_temporal_smoothing=True,
        use_sliding_windows=True,
        track_selection="quality",
        multi_track_aggregation=False,
        filter_tiny_boxes=True,
    )
    _, slide_conf, _, slide_probs, _ = _classify_track(lstm_model, frames, slide_cfg)
    slide_idx = int(np.argmax(slide_probs))

    return {
        "last_50_class": CLASSES[last_idx],
        "last_50_confidence": round(float(last_probs[last_idx]), 4),
        "sliding_class": CLASSES[slide_idx],
        "sliding_confidence": round(slide_conf, 4),
        "predictions_agree": last_idx == slide_idx,
        "window_count": len(_sliding_windows(smoothed, SEQ_LEN, STRIDE)),
    }


def benchmark_videos(video_dir: Path, configs: list):
    """Full pipeline timing and prediction comparison when models + videos exist."""
    from pipeline import run_pipeline_with_config

    videos = sorted(
        p for p in video_dir.iterdir()
        if p.suffix.lower() in (".mp4", ".mov", ".avi", ".mkv", ".webm")
    )
    if not videos:
        return {"skipped": True, "reason": "no videos found"}

    rows = []
    for video in videos:
        for cfg in configs:
            start = time.perf_counter()
            try:
                result = run_pipeline_with_config(str(video), cfg)
                elapsed = time.perf_counter() - start
                rows.append({
                    "video": video.name,
                    "config": cfg.label(),
                    "predicted_class": result["predicted_class"],
                    "confidence": round(result["confidence"], 4),
                    "margin": round(result["confidence_margin"], 4),
                    "seconds": round(elapsed, 3),
                    "error": None,
                })
            except Exception as exc:
                rows.append({
                    "video": video.name,
                    "config": cfg.label(),
                    "error": str(exc),
                })
    return {"skipped": False, "rows": rows}


def recommend_defaults(synthetic: dict) -> dict:
    rec = {
        "use_clahe": False,
        "use_temporal_smoothing": True,
        "use_sliding_windows": True,
        "track_selection": "quality",
        "multi_track_aggregation": False,
        "reasons": [],
    }

    rec["reasons"].append(
        "CLAHE disabled: run_tracking_new3.py builds LSTM training data without CLAHE."
    )

    if synthetic.get("track_selection", {}).get("quality_beats_longest"):
        rec["reasons"].append(
            "Quality track selection: synthetic benchmark prefers high-quality short track over noisy long track."
        )
    else:
        rec["track_selection"] = "longest"
        rec["reasons"].append("Quality track selection did not beat longest on synthetic test — using longest.")

    if synthetic.get("multi_track", {}).get("multi_track_changed_prediction"):
        rec["multi_track_aggregation"] = False
        rec["reasons"].append(
            "Multi-track aggregation rejected: weak secondary track changed prediction on synthetic test."
        )

    smoothing_helped = any(r.get("smoothing_corrected_label") for r in synthetic.get("label_stability", []))
    if smoothing_helped:
        rec["reasons"].append("Temporal smoothing corrected majority label under injected noise.")
    else:
        rec["use_temporal_smoothing"] = True
        rec["reasons"].append("Temporal smoothing kept enabled (low risk; stabilizes per-frame YOLO flicker).")

    lstm = synthetic.get("lstm_paths")
    if lstm:
        if lstm.get("predictions_agree"):
            rec["reasons"].append(
                "Sliding windows kept: agrees with last-50 on synthetic LSTM test; matches training windowing."
            )
        else:
            rec["reasons"].append(
                "Sliding windows kept: differs from last-50 but matches training dataset generation (stride=10)."
            )

    return rec


def main():
    parser = argparse.ArgumentParser(description="Benchmark inference strategies")
    parser.add_argument("--videos", type=Path, default=BACKEND / "benchmark_videos", help="Optional demo videos dir")
    parser.add_argument("--out", type=Path, default=BACKEND / "benchmark_results.json")
    args = parser.parse_args()

    synthetic = {
        "label_stability": benchmark_label_stability(),
        "track_selection": benchmark_track_selection(),
        "multi_track": benchmark_multi_track_aggregation(),
    }

    if LSTM_WEIGHTS.is_file():
        try:
            lstm = _load_lstm()
            synthetic["lstm_paths"] = benchmark_lstm_paths(lstm)
        except Exception as exc:
            synthetic["lstm_paths_error"] = str(exc)
    else:
        synthetic["lstm_paths"] = None
        synthetic["lstm_paths_note"] = f"LSTM weights missing at {LSTM_WEIGHTS}"

    video_benchmark = {"skipped": True, "reason": "video dir missing"}
    if args.videos.is_dir():
        configs = [
            InferenceConfig.baseline_main(),
            InferenceConfig.production_defaults(),
        ]
        video_benchmark = benchmark_videos(args.videos, configs)

    report = {
        "synthetic": synthetic,
        "video_benchmark": video_benchmark,
        "recommended_defaults": recommend_defaults(synthetic),
    }

    args.out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    print(f"\nWritten -> {args.out}")


if __name__ == "__main__":
    main()
