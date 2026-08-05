"""
pipeline.py

Full coral-health inference pipeline: uploaded video -> class + confidence +
EigenCAM heatmap + attention weights.

Inference strategies are controlled by InferenceConfig (see inference_config.py).
Run benchmark_inference.py to compare strategies before changing defaults.
"""

import base64
import logging
import math
import os
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from ultralytics import YOLO
from pytorch_grad_cam import EigenCAM

from inference_config import InferenceConfig

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[1]
YOLO_WEIGHTS = REPO_ROOT / "models" / "model" / "best.pt"
LSTM_WEIGHTS = REPO_ROOT / "models" / "lstm_attention_final.pt"

CLASSES = {0: "Healthy", 1: "Bleached", 2: "Dead"}
NUM_CLASSES = len(CLASSES)

CONF_THRESH = 0.25
CONF_THRESH_BY_CLASS = {0: 0.18, 1: CONF_THRESH, 2: CONF_THRESH}
YOLO_CALL_CONF = min(CONF_THRESH_BY_CLASS.values())

MIN_FRAMES = 5
SEQ_LEN = 50
STRIDE = 10
MIN_CROP_SIDE = 16
SMOOTH_WINDOW = 5

LOW_CONF_THRESHOLD = 0.55
LOW_MARGIN_THRESHOLD = 0.12
MAX_FRAMES_DEFAULT = 300

DEVICE = torch.device("cpu")
DEBUG = os.environ.get("CORAL_DEBUG", "0").strip().lower() in ("1", "true", "yes")


def _dbg(msg):
    if DEBUG:
        logger.info("[pipeline-debug] %s", msg)


def apply_clahe(img):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l = clahe.apply(l)
    return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)


class BiLSTMAttention(nn.Module):
    def __init__(self, n_features=4, hidden_dim=64, attn_dim=32, n_classes=3, dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden_dim, batch_first=True, bidirectional=True)
        self.attn_W = nn.Linear(hidden_dim * 2, attn_dim)
        self.attn_v = nn.Linear(attn_dim, 1, bias=False)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim * 2, n_classes)

    def forward(self, x, lengths):
        B, T, _ = x.shape
        packed = nn.utils.rnn.pack_padded_sequence(
            x, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        packed_out, _ = self.lstm(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(packed_out, batch_first=True, total_length=T)
        mask = torch.arange(T).unsqueeze(0).to(x.device) < lengths.unsqueeze(1)
        scores = self.attn_v(torch.tanh(self.attn_W(out))).squeeze(-1)
        scores = scores.masked_fill(~mask, float("-inf"))
        weights = torch.softmax(scores, dim=1).unsqueeze(-1)
        context = self.dropout((out * weights).sum(dim=1))
        return self.fc(context), weights.squeeze(-1)


def _load_lstm():
    if not LSTM_WEIGHTS.is_file():
        raise FileNotFoundError(
            f"LSTM weights not found at {LSTM_WEIGHTS}. "
            "Place lstm_attention_final.pt under models/ before running inference."
        )
    ckpt = torch.load(LSTM_WEIGHTS, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    model = BiLSTMAttention(
        n_features=cfg["n_features"],
        hidden_dim=cfg["hidden_dim"],
        attn_dim=cfg["attn_dim"],
        n_classes=cfg["n_classes"],
        dropout=cfg["dropout"],
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model


class YOLOWrapper(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        preds = self.model(x)
        out = preds[0] if isinstance(preds, (list, tuple)) else preds
        return out[:, 4:, :].sum(dim=-1)


def _get_eigencam(eigen_cam, crop_rgb):
    """Localized EigenCAM overlay on the detected coral crop only."""
    import sys

    repo_root = Path(__file__).resolve().parents[1]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from src.explainability.eigencam_localized import normalize_cam, overlay_cam_on_image

    h, w = crop_rgb.shape[:2]
    resized = cv2.resize(crop_rgb, (640, 640))
    tensor = torch.from_numpy(resized.transpose(2, 0, 1)).float().unsqueeze(0) / 255.0
    raw = eigen_cam(input_tensor=tensor)[0]
    cam_640 = normalize_cam(raw, low_pct=8.0, high_pct=90.0, activation_pct=62.0)
    cam_640 = cv2.GaussianBlur(cam_640, (5, 5), 0)
    peak = cam_640.max()
    if peak > 0:
        cam_640 = cam_640 / peak
    cam = cv2.resize(cam_640, (w, h), interpolation=cv2.INTER_LINEAR)
    return overlay_cam_on_image(crop_rgb, cam, alpha=0.40)


def _extract_frames(video_path, config: InferenceConfig, max_frames=MAX_FRAMES_DEFAULT):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {video_path}")

    _dbg(
        f"_extract_frames: '{video_path}' clahe={config.use_clahe} max_frames={max_frames}"
    )

    frames = []
    while len(frames) < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        if config.use_clahe:
            frame = apply_clahe(frame)
        frames.append(frame)
    cap.release()

    if not frames:
        raise ValueError("No frames could be read from the uploaded video.")
    return frames


def _valid_box(x1, y1, x2, y2, w, h):
    """Reject NaN/inf and degenerate coordinates."""
    coords = (x1, y1, x2, y2)
    if any(not math.isfinite(c) for c in coords):
        return False
    if x2 <= x1 or y2 <= y1:
        return False
    if x1 >= w or y1 >= h:
        return False
    return True


def _track_frames(model, frames, config: InferenceConfig):
    coral_sequences = {}
    # coral_id -> {"best": (conf, crop_rgb, cls_id), "by_class": {cls_id: (conf, crop_rgb)}}
    best_crop_by_track = {}

    frames_with_no_boxes = 0
    frames_with_no_track_id = 0
    filtered_by_class_thresh = 0
    filtered_tiny_crop = 0
    filtered_invalid_box = 0

    for frame_idx, frame in enumerate(frames):
        results = model.track(
            source=frame,
            imgsz=640,
            conf=YOLO_CALL_CONF,
            iou=0.45,
            tracker="bytetrack.yaml",
            persist=True,
            verbose=False,
        )
        if not results or results[0].boxes is None:
            frames_with_no_boxes += 1
            continue
        boxes = results[0].boxes
        if boxes.id is None:
            frames_with_no_track_id += 1
            continue

        track_ids = boxes.id.cpu().numpy().astype(int)
        confs = boxes.conf.cpu().numpy()
        yolo_cls = boxes.cls.cpu().numpy().astype(int)
        xyxy = boxes.xyxy.cpu().numpy()

        h, w = frame.shape[:2]
        for tid, conf, cls_id, box in zip(track_ids, confs, yolo_cls, xyxy):
            cls_id = int(cls_id)
            if conf < CONF_THRESH_BY_CLASS.get(cls_id, CONF_THRESH):
                filtered_by_class_thresh += 1
                continue

            x1, y1, x2, y2 = map(int, box)
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            if not _valid_box(x1, y1, x2, y2, w, h):
                filtered_invalid_box += 1
                continue
            if config.filter_tiny_boxes and (
                (x2 - x1) < MIN_CROP_SIDE or (y2 - y1) < MIN_CROP_SIDE
            ):
                filtered_tiny_crop += 1
                continue

            coral_id = f"coral_{tid}"
            coral_sequences.setdefault(coral_id, []).append({
                "frame": frame_idx,
                "class_id": cls_id,
                "conf": round(float(conf), 4),
            })

            crop = frame[y1:y2, x1:x2]
            if crop.size == 0:
                continue
            crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            fconf = float(conf)
            entry = best_crop_by_track.setdefault(
                coral_id, {"best": None, "by_class": {}}
            )
            prev_best = entry["best"]
            if prev_best is None or fconf > prev_best[0]:
                entry["best"] = (fconf, crop_rgb, cls_id)
            prev_cls = entry["by_class"].get(cls_id)
            if prev_cls is None or fconf > prev_cls[0]:
                entry["by_class"][cls_id] = (fconf, crop_rgb)

    valid = {k: v for k, v in coral_sequences.items() if len(v) >= MIN_FRAMES}

    _dbg(
        f"_track_frames: {len(valid)} valid tracks "
        f"(no_boxes={frames_with_no_boxes}, no_id={frames_with_no_track_id}, "
        f"conf_filtered={filtered_by_class_thresh}, tiny={filtered_tiny_crop}, "
        f"invalid_box={filtered_invalid_box})"
    )
    return valid, best_crop_by_track


def _smooth_track_frames(frames, window=SMOOTH_WINDOW):
    if not frames:
        return frames
    half = max(1, window // 2)
    smoothed = []
    for i in range(len(frames)):
        lo = max(0, i - half)
        hi = min(len(frames), i + half + 1)
        chunk = frames[lo:hi]
        class_weights = [0.0, 0.0, 0.0]
        for fr in chunk:
            class_weights[fr["class_id"]] += fr["conf"]
        best_cls = int(np.argmax(class_weights))
        winning = [fr["conf"] for fr in chunk if fr["class_id"] == best_cls]
        sm_conf = float(np.mean(winning)) if winning else chunk[len(chunk) // 2]["conf"]
        smoothed.append({
            "frame": frames[i]["frame"],
            "class_id": best_cls,
            "conf": round(sm_conf, 4),
        })
    return smoothed


def _sliding_windows(frames, seq_len, stride):
    if len(frames) <= seq_len:
        return [frames]
    windows = []
    for start in range(0, len(frames) - seq_len + 1, stride):
        windows.append(frames[start:start + seq_len])
    last = frames[-seq_len:]
    if not windows or windows[-1] != last:
        windows.append(last)
    return windows


def _frames_to_feature_window(window_frames):
    features = []
    for fr in window_frames:
        onehot = [0.0, 0.0, 0.0]
        onehot[fr["class_id"]] = 1.0
        features.append(onehot + [fr["conf"]])
    length = len(features)
    while len(features) < SEQ_LEN:
        features.append([0.0, 0.0, 0.0, 0.0])
    return features, length


def _track_quality_score(frames):
    n = len(frames)
    mean_conf = float(np.mean([f["conf"] for f in frames]))
    cls_counts = Counter(f["class_id"] for f in frames)
    majority_frac = max(cls_counts.values()) / n
    effective_len = min(n, SEQ_LEN)
    return effective_len * mean_conf * majority_frac


def _classify_track_last50(lstm_model, track_frames, use_smoothing: bool):
    """Baseline main-branch path: optional smooth, then last SEQ_LEN frames only."""
    frames = _smooth_track_frames(track_frames) if use_smoothing else track_frames
    features, length = _frames_to_feature_window(frames[-SEQ_LEN:])
    x = torch.tensor([features], dtype=torch.float32)
    lengths = torch.tensor([length], dtype=torch.long)
    with torch.no_grad():
        logits, attn_weights = lstm_model(x, lengths)
        probs = torch.softmax(logits, dim=1)[0].cpu().numpy()
    pred_idx = int(np.argmax(probs))
    confidence = float(probs[pred_idx])
    sorted_probs = np.sort(probs)
    margin = float(sorted_probs[-1] - sorted_probs[-2]) if NUM_CLASSES >= 2 else confidence
    return pred_idx, confidence, margin, probs, attn_weights[0, :length].tolist()


def _classify_track_sliding(lstm_model, track_frames, use_smoothing: bool):
    """Training-matched sliding windows with confidence-weighted aggregation."""
    frames = _smooth_track_frames(track_frames) if use_smoothing else track_frames
    windows = _sliding_windows(frames, SEQ_LEN, STRIDE)

    weighted_probs = []
    best_attn = None
    best_attn_score = -1.0

    for win in windows:
        features, length = _frames_to_feature_window(win)
        x = torch.tensor([features], dtype=torch.float32)
        lengths = torch.tensor([length], dtype=torch.long)
        with torch.no_grad():
            logits, attn_weights = lstm_model(x, lengths)
            probs = torch.softmax(logits, dim=1)[0].cpu().numpy()

        window_weight = float(np.max(probs)) * (length / SEQ_LEN)
        weighted_probs.append((probs, window_weight))

        attn_score = float(np.max(probs))
        if attn_score > best_attn_score:
            best_attn_score = attn_score
            best_attn = attn_weights[0, :length].tolist()

    agg = np.zeros(NUM_CLASSES, dtype=np.float64)
    total_w = 0.0
    for probs, w in weighted_probs:
        agg += probs * w
        total_w += w
    if total_w > 0:
        agg /= total_w
    else:
        agg = weighted_probs[0][0]

    pred_idx = int(np.argmax(agg))
    confidence = float(agg[pred_idx])
    sorted_probs = np.sort(agg)
    margin = float(sorted_probs[-1] - sorted_probs[-2]) if NUM_CLASSES >= 2 else confidence
    return pred_idx, confidence, margin, agg, best_attn or []


def _classify_track(lstm_model, track_frames, config: InferenceConfig):
    if config.use_sliding_windows:
        return _classify_track_sliding(
            lstm_model, track_frames, config.use_temporal_smoothing
        )
    return _classify_track_last50(
        lstm_model, track_frames, config.use_temporal_smoothing
    )


def _select_representative_track(sequences, config: InferenceConfig):
    if config.track_selection == "longest":
        return max(sequences.items(), key=lambda kv: len(kv[1]))
    return max(sequences.items(), key=lambda kv: _track_quality_score(kv[1]))


def _aggregate_track_predictions(track_results):
    global_agg = np.zeros(NUM_CLASSES, dtype=np.float64)
    total_q = 0.0
    for tr in track_results:
        w = tr["quality"]
        global_agg += tr["agg_probs"] * w
        total_q += w
    if total_q > 0:
        global_agg /= total_q
    else:
        global_agg = track_results[0]["agg_probs"]

    pred_idx = int(np.argmax(global_agg))
    confidence = float(global_agg[pred_idx])
    sorted_probs = np.sort(global_agg)
    margin = float(sorted_probs[-1] - sorted_probs[-2]) if NUM_CLASSES >= 2 else confidence
    return pred_idx, confidence, margin, global_agg


def _pick_crop_for_prediction(coral_id, pred_idx, best_crops):
    """EigenCAM crop aligned with final predicted class when possible."""
    entry = best_crops.get(coral_id)
    if entry is None:
        return None
    by_class = entry.get("by_class", {})
    if pred_idx in by_class:
        return by_class[pred_idx][1]
    best = entry.get("best")
    return best[1] if best else None


def _is_low_confidence(confidence, margin):
    return confidence < LOW_CONF_THRESHOLD or margin < LOW_MARGIN_THRESHOLD


def _approx_frame_metrics(track_frames, attention_weights, config: InferenceConfig):
    """Align per-frame detection confidences with attention weights for the UI timeline."""
    if not attention_weights:
        return []
    frames = (
        _smooth_track_frames(track_frames)
        if config.use_temporal_smoothing
        else list(track_frames)
    )
    n = len(attention_weights)
    tail = frames[-max(n, SEQ_LEN):]
    if len(tail) > n:
        tail = tail[-n:]
    metrics = []
    for i, w in enumerate(attention_weights):
        if i < len(tail):
            f = tail[i]
            metrics.append({
                "sequence_index": i + 1,
                "video_frame": f.get("frame"),
                "detection_confidence": f["conf"],
                "attention_weight": float(w),
            })
        else:
            metrics.append({
                "sequence_index": i + 1,
                "video_frame": None,
                "detection_confidence": None,
                "attention_weight": float(w),
            })
    return metrics


def _track_detection_stats(track_frames):
    confs = [f["conf"] for f in track_frames]
    if not confs:
        return None, None, None
    return (
        round(float(np.mean(confs)), 4),
        round(float(max(confs)), 4),
        round(float(min(confs)), 4),
    )


_yolo_model = None
_lstm_model = None
_eigen_cam = None


def _get_models():
    global _yolo_model, _lstm_model, _eigen_cam
    if not YOLO_WEIGHTS.is_file():
        raise FileNotFoundError(
            f"YOLO weights not found at {YOLO_WEIGHTS}. "
            "Place best.pt under models/model/ before running inference."
        )
    if _yolo_model is None:
        _yolo_model = YOLO(YOLO_WEIGHTS)
        yolo_nn = _yolo_model.model
        yolo_nn.eval()
        wrapped = YOLOWrapper(yolo_nn)
        target_layers = [yolo_nn.model[7]]
        _eigen_cam = EigenCAM(wrapped, target_layers)
        logger.info("Loaded YOLO weights from %s", YOLO_WEIGHTS)
    if _lstm_model is None:
        _lstm_model = _load_lstm()
        logger.info("Loaded LSTM weights from %s", LSTM_WEIGHTS)
    return _yolo_model, _lstm_model, _eigen_cam


def run_pipeline_with_config(video_path, config: InferenceConfig, skip_eigencam: bool = False):
    yolo_model, lstm_model, eigen_cam = _get_models()

    frames = _extract_frames(video_path, config)
    sequences, best_crops = _track_frames(yolo_model, frames, config)

    if not sequences:
        raise ValueError(
            "No coral detections with a stable track were found in this video. "
            "Try a clip with a clearly visible coral colony, stable lighting, and minimal motion blur."
        )

    track_results = []
    for coral_id, track_frames in sequences.items():
        quality = _track_quality_score(track_frames)
        pred_idx, conf, margin, agg_probs, attn = _classify_track(
            lstm_model, track_frames, config
        )
        track_results.append({
            "coral_id": coral_id,
            "quality": quality,
            "length": len(track_frames),
            "pred_idx": pred_idx,
            "confidence": conf,
            "margin": margin,
            "agg_probs": agg_probs,
            "attention": attn,
        })

    rep_coral_id, rep_frames = _select_representative_track(sequences, config)
    representative = next(t for t in track_results if t["coral_id"] == rep_coral_id)

    if config.multi_track_aggregation and len(track_results) > 1:
        pred_idx, confidence, margin, global_agg = _aggregate_track_predictions(track_results)
    else:
        pred_idx = representative["pred_idx"]
        confidence = representative["confidence"]
        margin = representative["margin"]
        global_agg = representative["agg_probs"]

    predicted_class = CLASSES[pred_idx]
    attention_weights = representative["attention"]

    low_confidence = _is_low_confidence(confidence, margin)
    warning = (
        "Low confidence prediction – additional inspection recommended."
        if low_confidence else None
    )

    _dbg(
        f"run_pipeline config={config.label()} tracks={len(track_results)} "
        f"rep={rep_coral_id} pred={predicted_class} conf={confidence:.4f}"
    )

    crop_rgb = _pick_crop_for_prediction(rep_coral_id, pred_idx, best_crops)

    eigencam_b64 = None
    if crop_rgb is not None and not skip_eigencam:
        try:
            overlay = _get_eigencam(eigen_cam, crop_rgb)
            ok, buf = cv2.imencode(".png", cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
            if ok:
                eigencam_b64 = base64.b64encode(buf.tobytes()).decode("ascii")
        except Exception:
            logger.exception("EigenCAM failed for track %s", rep_coral_id)

    class_probabilities = {CLASSES[i]: float(global_agg[i]) for i in range(NUM_CLASSES)}

    track_summaries = []
    track_lengths = []
    for tr in track_results:
        tid = tr["coral_id"]
        avg_det, max_det, min_det = _track_detection_stats(sequences[tid])
        track_lengths.append(tr["length"])
        track_summaries.append({
            "coral_id": tid,
            "track_length": tr["length"],
            "quality_score": round(float(tr["quality"]), 4),
            "predicted_class": CLASSES[tr["pred_idx"]],
            "confidence": tr["confidence"],
            "margin": tr["margin"],
            "avg_detection_confidence": avg_det,
            "max_detection_confidence": max_det,
            "min_detection_confidence": min_det,
        })

    rep_track_frames = sequences[rep_coral_id]
    frame_metrics = _approx_frame_metrics(rep_track_frames, attention_weights, config)

    return {
        "predicted_class": predicted_class,
        "confidence": confidence,
        "confidence_margin": margin,
        "class_probabilities": class_probabilities,
        "low_confidence": low_confidence,
        "warning": warning,
        "tracks_analyzed": len(track_results),
        "representative_track": rep_coral_id,
        "frames_processed": len(frames),
        "sequence_length": len(attention_weights),
        "inference_config": config.label(),
        "track_summaries": track_summaries,
        "frame_metrics": frame_metrics,
        "eigencam_heatmap_base64": eigencam_b64,
        "attention_weights": attention_weights,
    }


def run_pipeline(video_path):
    """Run inference with production defaults (InferenceConfig.from_env())."""
    return run_pipeline_with_config(video_path, InferenceConfig.from_env())
