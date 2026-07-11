"""
debug_compare.py

Debug helper for the Healthy(video8) -> Dead discrepancy between
attention_viz.py's picture of coralvos_video8 and the Flask pipeline's
picture of the same footage re-encoded to mp4.

Runs the SAME tracking function (pipeline._track_frames) over two different
frame sources so the only variable is how the frames were obtained:

  Path A ("pipeline"): pipeline._extract_frames() on the uploaded/re-encoded
                        mp4 -- i.e. exactly what app.py -> pipeline.run_pipeline
                        sees. Includes CLAHE, since pipeline._extract_frames
                        applies it.

  Path B ("direct"):    the original frames 16-42 read straight off disk from
                         VIDEO/frames/coralvos/coralvos_video8/, no CLAHE, no
                         video encode/decode -- i.e. what run_tracking_new3.py
                         (and therefore the lstm_dataset_expanded.json /
                         attention_viz.py sequence for video8) actually saw.

Does not change any pipeline logic -- just re-runs the existing functions
on two inputs and prints a diff-friendly summary.

Run: python debug_compare.py [path/to/reencoded_video8.mp4]
"""

import glob
import os
import sys
from collections import Counter

import cv2

import pipeline as P

RAW_FRAMES_DIR = os.path.expanduser(
    "~/coral_project/VIDEO/frames/coralvos/coralvos_video8"
)
FRAME_RANGE = (16, 42)  # inclusive, matches the labeled Healthy segment
DEFAULT_VIDEO = os.path.join(os.path.dirname(__file__), "test_healthy_video8.mp4")


def load_raw_frames(frame_dir, lo, hi):
    """Read frames_dir/*_{lo:05d}.jpg .. *_{hi:05d}.jpg directly, no CLAHE."""
    frames = []
    used_files = []
    for n in range(lo, hi + 1):
        matches = glob.glob(os.path.join(frame_dir, f"*_{n:05d}.jpg"))
        if not matches:
            print(f"[direct] WARNING: no file found for frame index {n}")
            continue
        img = cv2.imread(matches[0])
        if img is None:
            print(f"[direct] WARNING: could not decode {matches[0]}")
            continue
        frames.append(img)
        used_files.append(os.path.basename(matches[0]))
    return frames, used_files


def summarize(label, sequences):
    print(f"\n--- {label}: {len(sequences)} valid track(s) ---")
    for coral_id, seq in sorted(sequences.items()):
        cls_dist = Counter(fr["class_id"] for fr in seq)
        dist_str = ", ".join(f"{P.CLASSES[c]}={n}" for c, n in sorted(cls_dist.items()))
        frame_range = f"[{seq[0]['frame']}-{seq[-1]['frame']}]"
        print(f"  {coral_id}: {len(seq)} frames {frame_range}, class dist: {dist_str}")
    if not sequences:
        print("  (none)")
    return sequences


def main():
    video_path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_VIDEO

    yolo_model, _lstm_model, _eigen_cam = P._get_models()

    # ── Path B first: direct frames 16-42, no CLAHE, no re-encode ──────────
    print("=" * 70)
    print(f"[direct] loading raw frames {FRAME_RANGE[0]}-{FRAME_RANGE[1]} from {RAW_FRAMES_DIR}")
    raw_frames, used_files = load_raw_frames(RAW_FRAMES_DIR, *FRAME_RANGE)
    print(f"[direct] loaded {len(raw_frames)} frames: {used_files[0]} .. {used_files[-1]}")
    direct_sequences, _ = P._track_frames(yolo_model, raw_frames)
    summarize("Path B: direct frames (attention_viz.py's view)", direct_sequences)

    # ── Path A: pipeline's own extraction on the re-encoded upload ─────────
    print("\n" + "=" * 70)
    if not os.path.exists(video_path):
        print(f"[pipeline] SKIPPED: video not found at {video_path}")
        return
    print(f"[pipeline] running pipeline._extract_frames on {video_path}")
    pipeline_frames = P._extract_frames(video_path)
    pipeline_sequences, _ = P._track_frames(yolo_model, pipeline_frames)
    summarize("Path A: pipeline (re-encoded upload, with CLAHE)", pipeline_sequences)

    # ── Diff summary ────────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("SUMMARY")
    print(f"  direct frames read   : {len(raw_frames)} (expected {FRAME_RANGE[1] - FRAME_RANGE[0] + 1})")
    print(f"  pipeline frames read : {len(pipeline_frames)}")
    print(f"  direct valid tracks  : {len(direct_sequences)}")
    print(f"  pipeline valid tracks: {len(pipeline_sequences)}")
    print("  NOTE: pipeline runs over the FULL re-encoded video (up to max_frames=300),")
    print("        not just frames 16-42 -- so 'representative = longest track' in")
    print("        run_pipeline() may pick a track from a totally different part of")
    print("        the video than the one attention_viz.py evaluated.")


if __name__ == "__main__":
    main()
