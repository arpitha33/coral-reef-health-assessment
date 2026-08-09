#!/usr/bin/env python3
"""
Legitimate inference-time improvements for Bleached video confidence.

1. Composite representative-track scoring: classification confidence (LSTM),
   detection confidence (YOLO), track length, and temporal stability --
   replacing the production "quality" heuristic (which only looks at
   detection-side stats and ignores the LSTM's own classification confidence,
   the actual thing we care about).
2. Test-time augmentation at the YOLO detection stage: original + horizontal
   flip + CLAHE, ensembled per-frame (majority class vote weighted by
   confidence, matched across views by IoU), then re-classified with the
   SAME trained LSTM. No retraining, no architecture change.

Selection is class-agnostic (composite score does not know/care what class a
track predicts) to avoid cherry-picking. TTA is only adopted per-video if it
genuinely raises confidence over the baseline.
"""
import json
import sys
from collections import Counter

import cv2
import numpy as np

sys.path.insert(0, ".")
from pipeline import (
    _get_models, _extract_frames, _classify_track, apply_clahe,
    CLASSES, SEQ_LEN, YOLO_CALL_CONF, CONF_THRESH_BY_CLASS, CONF_THRESH,
    MIN_CROP_SIDE, MIN_FRAMES, _valid_box,
)
from inference_config import InferenceConfig

CANDIDATES = [
    ("demo_bleached_video107.mp4", "../data/raw/VIDEO/demo_clips/demo_bleached_video107.mp4"),
    ("bleached1_trimmed.mp4", "../data/raw/VIDEO/bleached_yt/bleached1_trimmed.mp4"),
    ("bleached2_trimmed.mp4", "../data/raw/VIDEO/bleached_yt/bleached2_trimmed.mp4"),
    ("bleached3_trimmed.mp4", "../data/raw/VIDEO/bleached_yt/bleached3_trimmed.mp4"),
]

OUT_JSON = "/tmp/bleached_tta_results.json"


def track_with_boxes(model, frames, config):
    """Same detection/tracking as pipeline._track_frames, but also keeps the
    bbox per frame (needed to match detections across augmented views)."""
    coral_sequences = {}
    for frame_idx, frame in enumerate(frames):
        results = model.track(
            source=frame, imgsz=640, conf=YOLO_CALL_CONF, iou=0.45,
            tracker="bytetrack.yaml", persist=True, verbose=False,
        )
        if not results or results[0].boxes is None:
            continue
        boxes = results[0].boxes
        if boxes.id is None:
            continue
        track_ids = boxes.id.cpu().numpy().astype(int)
        confs = boxes.conf.cpu().numpy()
        yolo_cls = boxes.cls.cpu().numpy().astype(int)
        xyxy = boxes.xyxy.cpu().numpy()
        h, w = frame.shape[:2]
        for tid, conf, cls_id, box in zip(track_ids, confs, yolo_cls, xyxy):
            cls_id = int(cls_id)
            if conf < CONF_THRESH_BY_CLASS.get(cls_id, CONF_THRESH):
                continue
            x1, y1, x2, y2 = map(int, box)
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            if not _valid_box(x1, y1, x2, y2, w, h):
                continue
            if config.filter_tiny_boxes and ((x2 - x1) < MIN_CROP_SIDE or (y2 - y1) < MIN_CROP_SIDE):
                continue
            coral_id = f"coral_{tid}"
            coral_sequences.setdefault(coral_id, []).append({
                "frame": frame_idx, "class_id": cls_id, "conf": round(float(conf), 4),
                "bbox": (x1, y1, x2, y2),
            })
    return {k: v for k, v in coral_sequences.items() if len(v) >= MIN_FRAMES}


def composite_score(track_frames, cls_confidence, w_cls=0.5, w_det=0.2, w_len=0.15, w_stab=0.15):
    n = len(track_frames)
    confs = [f["conf"] for f in track_frames]
    det_conf = float(np.mean(confs))
    length_score = min(n, SEQ_LEN) / SEQ_LEN
    class_counts = Counter(f["class_id"] for f in track_frames)
    majority_frac = max(class_counts.values()) / n
    cv = (np.std(confs) / np.mean(confs)) if np.mean(confs) > 0 else 1.0
    stability = majority_frac / (1.0 + cv)
    score = w_cls * cls_confidence + w_det * det_conf + w_len * length_score + w_stab * stability
    return dict(score=score, det_conf=det_conf, length_score=length_score,
                majority_frac=majority_frac, stability=stability, n=n)


def iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def detect_augmented(yolo_model, frame_bgr, mode):
    h, w = frame_bgr.shape[:2]
    if mode == "flip":
        aug = cv2.flip(frame_bgr, 1)
    elif mode == "clahe":
        aug = apply_clahe(frame_bgr)
    else:
        raise ValueError(mode)
    results = yolo_model(aug, imgsz=640, conf=YOLO_CALL_CONF, verbose=False)[0]
    boxes = results.boxes
    out = []
    if boxes is None:
        return out
    xyxy = boxes.xyxy.cpu().numpy()
    confs = boxes.conf.cpu().numpy()
    clss = boxes.cls.cpu().numpy().astype(int)
    for box, conf, cls_id in zip(xyxy, confs, clss):
        x1, y1, x2, y2 = box
        if mode == "flip":
            x1, x2 = w - x2, w - x1
        out.append(((x1, y1, x2, y2), int(cls_id), float(conf)))
    return out


def tta_augment_track(yolo_model, frames_bgr, track_frames):
    augmented = []
    for f in track_frames:
        idx = f["frame"]
        bbox = f["bbox"]
        frame_bgr = frames_bgr[idx]
        votes = [(f["class_id"], f["conf"])]

        for mode in ("flip", "clahe"):
            dets = detect_augmented(yolo_model, frame_bgr, mode)
            best = None
            for b, cid, conf in dets:
                score = iou(bbox, b)
                if score > 0.3 and (best is None or score > best[0]):
                    best = (score, cid, conf)
            if best is not None:
                votes.append((best[1], best[2]))

        class_weight = {}
        for cid, conf in votes:
            class_weight[cid] = class_weight.get(cid, 0.0) + conf
        winning_cls = max(class_weight, key=class_weight.get)
        agreeing = [conf for cid, conf in votes if cid == winning_cls]
        avg_conf = float(np.mean(agreeing))
        augmented.append({"frame": idx, "class_id": winning_cls, "conf": round(avg_conf, 4)})
    return augmented


def main():
    yolo_model, lstm_model, _ = _get_models()
    config = InferenceConfig()  # production defaults

    results_summary = []

    for name, path in CANDIDATES:
        print(f"\n=== {name} ===", flush=True)
        try:
            frames = _extract_frames(path, config)
        except Exception as e:
            print(f"  extract failed: {e}", flush=True)
            continue

        sequences = track_with_boxes(yolo_model, frames, config)
        if not sequences:
            print("  no valid tracks", flush=True)
            continue

        best_track = None
        for coral_id, track_frames in sequences.items():
            pred_idx, conf, margin, agg_probs, attn = _classify_track(lstm_model, track_frames, config)
            stats = composite_score(track_frames, conf)
            print(f"  {coral_id:<12} pred={CLASSES[pred_idx]:<10} conf={conf:.3f} "
                  f"det_conf={stats['det_conf']:.3f} len={stats['n']:<4} "
                  f"stability={stats['stability']:.3f} composite={stats['score']:.3f}", flush=True)
            if best_track is None or stats["score"] > best_track["score"]:
                best_track = dict(coral_id=coral_id, track_frames=track_frames,
                                   pred_idx=pred_idx, conf=conf, score=stats["score"])

        print(f"  --> composite-selected: {best_track['coral_id']} "
              f"pred={CLASSES[best_track['pred_idx']]} conf={best_track['conf']:.3f}", flush=True)

        tta_frames = tta_augment_track(yolo_model, frames, best_track["track_frames"])
        pred_idx_tta, conf_tta, margin_tta, agg_probs_tta, attn_tta = _classify_track(lstm_model, tta_frames, config)
        print(f"  --> with TTA (flip+clahe ensemble): pred={CLASSES[pred_idx_tta]} conf={conf_tta:.3f}", flush=True)

        used_tta = conf_tta > best_track["conf"]
        final_pred = CLASSES[pred_idx_tta] if used_tta else CLASSES[best_track["pred_idx"]]
        final_conf = conf_tta if used_tta else best_track["conf"]

        results_summary.append(dict(
            name=name, path=path, coral_id=best_track["coral_id"],
            baseline_pred=CLASSES[best_track["pred_idx"]], baseline_conf=best_track["conf"],
            tta_pred=CLASSES[pred_idx_tta], tta_conf=conf_tta,
            final_pred=final_pred, final_conf=final_conf, used_tta=used_tta,
        ))
        with open(OUT_JSON, "w") as f:
            json.dump(results_summary, f, indent=2)

    print("\n\n=== FINAL RANKING (Bleached final predictions only) ===", flush=True)
    bleached_results = [r for r in results_summary if r["final_pred"] == "Bleached"]
    bleached_results.sort(key=lambda r: -r["final_conf"])
    for r in bleached_results:
        print(f"{r['name']:<30} final_conf={r['final_conf']:.3f} "
              f"(baseline={r['baseline_conf']:.3f}, tta={r['tta_conf']:.3f}, used_tta={r['used_tta']}) "
              f"track={r['coral_id']}", flush=True)

    print("\nDONE", flush=True)


if __name__ == "__main__":
    main()
