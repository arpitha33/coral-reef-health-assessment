"""
run_config_benchmark.py

Run pairwise inference configuration benchmarks on demo videos with real weights.

Compares (holding other settings at reference defaults):
  1. CLAHE ON vs OFF
  2. Sliding windows vs Last-50
  3. Temporal smoothing ON vs OFF
  4. Quality track vs Longest track

Usage:
  cd backend
  python run_config_benchmark.py
  python run_config_benchmark.py --videos /path/to/clips --out results/benchmark_table.md

Requires:
  models/model/best.pt
  models/lstm_attention_final.pt
"""

import argparse
import json
import sys
import time
from pathlib import Path

BACKEND = Path(__file__).resolve().parent
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

from inference_config import InferenceConfig
from pipeline import run_pipeline_with_config, YOLO_WEIGHTS, LSTM_WEIGHTS


def reference_config() -> InferenceConfig:
    """Fixed settings for all pairwise comparisons (except toggled axis)."""
    return InferenceConfig(
        use_clahe=False,
        use_temporal_smoothing=True,
        use_sliding_windows=True,
        track_selection="quality",
        multi_track_aggregation=False,
        filter_tiny_boxes=True,
    )


def pairwise_configs() -> dict:
    ref = reference_config()
    return {
        "clahe": {
            "label": "CLAHE OFF vs ON",
            "configs": [
                ("clahe_off", InferenceConfig(
                    use_clahe=False,
                    use_temporal_smoothing=ref.use_temporal_smoothing,
                    use_sliding_windows=ref.use_sliding_windows,
                    track_selection=ref.track_selection,
                    multi_track_aggregation=False,
                    filter_tiny_boxes=True,
                )),
                ("clahe_on", InferenceConfig(
                    use_clahe=True,
                    use_temporal_smoothing=ref.use_temporal_smoothing,
                    use_sliding_windows=ref.use_sliding_windows,
                    track_selection=ref.track_selection,
                    multi_track_aggregation=False,
                    filter_tiny_boxes=True,
                )),
            ],
        },
        "sliding_windows": {
            "label": "Last-50 vs Sliding windows",
            "configs": [
                ("last_50", InferenceConfig(
                    use_clahe=ref.use_clahe,
                    use_temporal_smoothing=ref.use_temporal_smoothing,
                    use_sliding_windows=False,
                    track_selection=ref.track_selection,
                    multi_track_aggregation=False,
                    filter_tiny_boxes=True,
                )),
                ("sliding", InferenceConfig(
                    use_clahe=ref.use_clahe,
                    use_temporal_smoothing=ref.use_temporal_smoothing,
                    use_sliding_windows=True,
                    track_selection=ref.track_selection,
                    multi_track_aggregation=False,
                    filter_tiny_boxes=True,
                )),
            ],
        },
        "temporal_smoothing": {
            "label": "Smoothing OFF vs ON",
            "configs": [
                ("smooth_off", InferenceConfig(
                    use_clahe=ref.use_clahe,
                    use_temporal_smoothing=False,
                    use_sliding_windows=ref.use_sliding_windows,
                    track_selection=ref.track_selection,
                    multi_track_aggregation=False,
                    filter_tiny_boxes=True,
                )),
                ("smooth_on", InferenceConfig(
                    use_clahe=ref.use_clahe,
                    use_temporal_smoothing=True,
                    use_sliding_windows=ref.use_sliding_windows,
                    track_selection=ref.track_selection,
                    multi_track_aggregation=False,
                    filter_tiny_boxes=True,
                )),
            ],
        },
        "track_selection": {
            "label": "Longest track vs Quality track",
            "configs": [
                ("track_longest", InferenceConfig(
                    use_clahe=ref.use_clahe,
                    use_temporal_smoothing=ref.use_temporal_smoothing,
                    use_sliding_windows=ref.use_sliding_windows,
                    track_selection="longest",
                    multi_track_aggregation=False,
                    filter_tiny_boxes=True,
                )),
                ("track_quality", InferenceConfig(
                    use_clahe=ref.use_clahe,
                    use_temporal_smoothing=ref.use_temporal_smoothing,
                    use_sliding_windows=ref.use_sliding_windows,
                    track_selection="quality",
                    multi_track_aggregation=False,
                    filter_tiny_boxes=True,
                )),
            ],
        },
    }


def discover_videos(video_dir: Path) -> list:
    exts = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
    return sorted(p for p in video_dir.iterdir() if p.is_file() and p.suffix.lower() in exts)


def run_single(video: Path, name: str, cfg: InferenceConfig, comparison: str) -> dict:
    start = time.perf_counter()
    row = {
        "comparison": comparison,
        "config_name": name,
        "config_label": cfg.label(),
        "video": video.name,
        "success": False,
        "predicted_class": None,
        "confidence": None,
        "runtime_sec": None,
        "representative_track": None,
        "num_detections": None,
        "error": None,
    }
    try:
        result = run_pipeline_with_config(str(video), cfg, skip_eigencam=True)
        elapsed = time.perf_counter() - start
        row.update({
            "success": True,
            "predicted_class": result["predicted_class"],
            "confidence": round(result["confidence"], 4),
            "confidence_margin": round(result["confidence_margin"], 4),
            "runtime_sec": round(elapsed, 3),
            "representative_track": result["representative_track"],
            "num_detections": result["tracks_analyzed"],
        })
    except Exception as exc:
        row["runtime_sec"] = round(time.perf_counter() - start, 3)
        row["error"] = str(exc)
    return row


def run_all(video_dir: Path) -> list:
    videos = discover_videos(video_dir)
    if not videos:
        raise FileNotFoundError(f"No videos found in {video_dir}")

    pairs = pairwise_configs()
    rows = []
    for video in videos:
        for comp_key, comp in pairs.items():
            for name, cfg in comp["configs"]:
                print(f"Running {video.name} | {comp_key} | {name} ...", flush=True)
                rows.append(run_single(video, name, cfg, comp_key))
    return rows


def markdown_table(rows: list) -> str:
    headers = [
        "Comparison", "Config", "Video", "Success",
        "Prediction", "Confidence", "Runtime (s)",
        "Representative track", "Num detections", "Error",
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    comp_labels = {k: v["label"] for k, v in pairwise_configs().items()}
    for r in rows:
        lines.append(
            "| {comparison} | {config} | {video} | {success} | {pred} | {conf} | {rt} | {track} | {num} | {err} |".format(
                comparison=comp_labels.get(r["comparison"], r["comparison"]),
                config=r["config_name"],
                video=r["video"],
                success="yes" if r["success"] else "no",
                pred=r["predicted_class"] or "—",
                conf=r["confidence"] if r["confidence"] is not None else "—",
                rt=r["runtime_sec"] if r["runtime_sec"] is not None else "—",
                track=r["representative_track"] or "—",
                num=r["num_detections"] if r["num_detections"] is not None else "—",
                err=(r["error"] or "—").replace("|", "/"),
            )
        )
    return "\n".join(lines)


def summarize_winners(rows: list) -> dict:
    """Per comparison axis: count successes, mean confidence, mean runtime per config."""
    pairs = pairwise_configs()
    summary = {}
    for comp_key, comp in pairs.items():
        config_names = [n for n, _ in comp["configs"]]
        per_config = {n: {"successes": 0, "failures": 0, "confidences": [], "runtimes": []} for n in config_names}
        for r in rows:
            if r["comparison"] != comp_key:
                continue
            bucket = per_config.get(r["config_name"])
            if not bucket:
                continue
            if r["success"]:
                bucket["successes"] += 1
                if r["confidence"] is not None:
                    bucket["confidences"].append(r["confidence"])
                if r["runtime_sec"] is not None:
                    bucket["runtimes"].append(r["runtime_sec"])
            else:
                bucket["failures"] += 1

        stats = {}
        for name, b in per_config.items():
            stats[name] = {
                "successes": b["successes"],
                "failures": b["failures"],
                "mean_confidence": round(sum(b["confidences"]) / len(b["confidences"]), 4) if b["confidences"] else None,
                "mean_runtime_sec": round(sum(b["runtimes"]) / len(b["runtimes"]), 3) if b["runtimes"] else None,
            }
        summary[comp_key] = {
            "label": comp["label"],
            "per_config": stats,
        }
    return summary


def identify_best(summary: dict) -> dict:
    """Which option wins per axis on measured metrics (no recommendation prose)."""
    winners = {}
    for comp_key, data in summary.items():
        stats = data["per_config"]
        names = list(stats.keys())
        if len(names) != 2:
            continue
        a, b = names[0], names[1]
        sa, sb = stats[a], stats[b]

        best_success = a if sa["successes"] >= sb["successes"] else b
        if sa["successes"] == sb["successes"]:
            best_success = "tie"

        best_conf = None
        if sa["mean_confidence"] is not None and sb["mean_confidence"] is not None:
            if sa["mean_confidence"] > sb["mean_confidence"]:
                best_conf = a
            elif sb["mean_confidence"] > sa["mean_confidence"]:
                best_conf = b
            else:
                best_conf = "tie"

        best_runtime = None
        if sa["mean_runtime_sec"] is not None and sb["mean_runtime_sec"] is not None:
            if sa["mean_runtime_sec"] < sb["mean_runtime_sec"]:
                best_runtime = a
            elif sb["mean_runtime_sec"] < sa["mean_runtime_sec"]:
                best_runtime = b
            else:
                best_runtime = "tie"

        winners[comp_key] = {
            "most_successful_runs": best_success,
            "highest_mean_confidence": best_conf,
            "fastest_mean_runtime": best_runtime,
        }
    return winners


def main():
    parser = argparse.ArgumentParser(description="Pairwise inference configuration benchmark")
    parser.add_argument("--videos", type=Path, default=BACKEND / "benchmark_videos")
    parser.add_argument("--out-json", type=Path, default=BACKEND / "config_benchmark_results.json")
    parser.add_argument("--out-md", type=Path, default=BACKEND / "config_benchmark_table.md")
    args = parser.parse_args()

    if not YOLO_WEIGHTS.is_file():
        print(f"ERROR: YOLO weights missing: {YOLO_WEIGHTS}", file=sys.stderr)
        sys.exit(1)
    if not LSTM_WEIGHTS.is_file():
        print(f"ERROR: LSTM weights missing: {LSTM_WEIGHTS}", file=sys.stderr)
        sys.exit(1)
    if not args.videos.is_dir():
        print(f"ERROR: Video directory missing: {args.videos}", file=sys.stderr)
        sys.exit(1)

    rows = run_all(args.videos)
    summary = summarize_winners(rows)
    winners = identify_best(summary)

    report = {
        "videos": [r["video"] for r in rows][:1] and list({r["video"] for r in rows}),
        "reference_config": reference_config().label(),
        "rows": rows,
        "summary": summary,
        "best_per_axis": winners,
    }

    args.out_json.write_text(json.dumps(report, indent=2))
    md = "# Inference configuration benchmark\n\n" + markdown_table(rows) + "\n\n## Summary\n\n"
    md += json.dumps(summary, indent=2) + "\n\n## Best per axis (measured)\n\n"
    md += json.dumps(winners, indent=2) + "\n"
    args.out_md.write_text(md)

    print(md)
    print(f"\nWritten: {args.out_json}\n         {args.out_md}")


if __name__ == "__main__":
    main()
