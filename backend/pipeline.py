"""
pipeline.py

Full coral-health inference pipeline: uploaded video -> class + confidence +
EigenCAM heatmap + attention weights.

Stages:
  optional CLAHE (off by default — matches lstm_dataset training path) ->
  YOLOv8s detection -> ByteTrack tracking -> temporal smoothing ->
  Bi-LSTM + soft attention (sliding-window aggregation) -> EigenCAM + attention (XAI)

Training data (run_tracking_new3.py) used raw frames without CLAHE, sliding windows
(seq_len=50, stride=10), and YOLO per-frame [one-hot class, confidence] features.
Inference mirrors that path unless overridden via environment variables.
"""

import base64
import logging
import os
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from ultralytics import YOLO
from pytorch_grad_cam import EigenCAM
from pytorch_grad_cam.utils.image import show_cam_on_image

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[1]
YOLO_WEIGHTS = REPO_ROOT / "models" / "model" / "best.pt"
LSTM_WEIGHTS = REPO_ROOT / "models" / "lstm_attention_final.pt"

CLASSES = {0: "Healthy", 1: "Bleached", 2: "Dead"}
NUM_CLASSES = len(CLASSES)

CONF_THRESH = 0.25
# Per-class confidence floor applied after detection: Healthy gets a lower bar
# than Bleached/Dead so borderline-confidence Healthy boxes aren't discarded.
CONF_THRESH_BY_CLASS = {0: 0.18, 1: CONF_THRESH, 2: CONF_THRESH}
YOLO_CALL_CONF = min(CONF_THRESH_BY_CLASS.values())

MIN_FRAMES = 5
SEQ_LEN = 50
STRIDE = 10  # matches run_tracking_new3.py dataset generation
MIN_CROP_SIDE = 16  # ignore tiny boxes (noise / fragment detections)

# Temporal smoothing: confidence-weighted majority vote over neighboring frames.
SMOOTH_WINDOW = 5

# Low-confidence advisory thresholds (no model retraining — heuristic on aggregated probs).
LOW_CONF_THRESHOLD = 0.55
LOW_MARGIN_THRESHOLD = 0.12

MAX_FRAMES_DEFAULT = 300

DEVICE = torch.device("cpu")

# CLAHE off by default — training sequences were built without CLAHE (run_tracking_new3.py).
USE_CLAHE = os.environ.get("CORAL_CLAHE", "0").strip().lower() in ("1", "true", "yes")
DEBUG = os.environ.get("CORAL_DEBUG", "0").strip().lower() in ("1", "true", "yes")


def _dbg(msg):
    if DEBUG:
        logger.info("[pipeline-debug] %s", msg)


# ── CLAHE preprocessing (clahe_experiment.py::apply_clahe) ──────────────────
def apply_clahe(img):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l = clahe.apply(l)
    return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)


# ── Bi-LSTM + soft additive attention (attention.viz.py) ─────────────────────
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


# ── EigenCAM wrapper (gradcam_fixed_dead.py) ─────────────────────────────────
class YOLOWrapper(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        preds = self.model(x)
        out = preds[0] if isinstance(preds, (list, tuple)) else preds
        return out[:, 4:, :].sum(dim=-1)


def _get_eigencam(eigen_cam, crop_rgb):
    h, w = crop_rgb.shape[:2]
    resized = cv2.resize(crop_rgb, (640, 640))
    crop_float = resized.astype(np.float32) / 255.0
    tensor = torch.from_numpy(resized.transpose(2, 0, 1)).float().unsqueeze(0) / 255.0
    grayscale = eigen_cam(input_tensor=tensor)[0]
    overlay_640 = show_cam_on_image(crop_float, grayscale, use_rgb=True)
    return cv2.resize(overlay_640, (w, h))


# ── Frame extraction ─────────────────────────────────────────────────────────
def _extract_frames(video_path, max_frames=MAX_FRAMES_DEFAULT):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {video_path}")

    reported_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    reported_fps = cap.get(cv2.CAP_PROP_FPS)
    reported_w = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    reported_h = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    _dbg(
        f"_extract_frames: '{video_path}' "
        f"(frame_count={reported_count}, fps={reported_fps}, "
        f"size={reported_w}x{reported_h}, max_frames={max_frames}, clahe={USE_CLAHE})"
    )

    frames = []
    while len(frames) < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        if USE_CLAHE:
            frame = apply_clahe(frame)
        frames.append(frame)
    cap.release()

    if not frames:
        raise ValueError("No frames could be read from the uploaded video.")

    _dbg(f"_extract_frames: decoded {len(frames)} frames (shape={frames[0].shape})")
    return frames


# ── Tracking + feature extraction (run_tracking_new3.py) ─────────────────────
def _track_frames(model, frames):
    """YOLOv8s + ByteTrack over an in-memory frame list."""
    coral_sequences = {}
    best_crop_by_track = {}  # coral_id -> (conf, crop_rgb, class_id)

    frames_with_no_boxes = 0
    frames_with_no_track_id = 0
    filtered_by_class_thresh = 0
    filtered_tiny_crop = 0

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
            if (x2 - x1) < MIN_CROP_SIDE or (y2 - y1) < MIN_CROP_SIDE:
                filtered_tiny_crop += 1
                continue

            coral_id = f"coral_{tid}"
            coral_sequences.setdefault(coral_id, []).append({
                "frame": frame_idx,
                "class_id": cls_id,
                "conf": round(float(conf), 4),
            })

            prev = best_crop_by_track.get(coral_id)
            if prev is None or conf > prev[0]:
                crop = frame[y1:y2, x1:x2]
                if crop.size > 0:
                    crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                    best_crop_by_track[coral_id] = (float(conf), crop_rgb, cls_id)

    valid = {k: v for k, v in coral_sequences.items() if len(v) >= MIN_FRAMES}

    _dbg(
        f"_track_frames: {len(frames)} frames -> "
        f"{len(valid)} valid tracks (no_boxes={frames_with_no_boxes}, "
        f"no_id={frames_with_no_track_id}, conf_filtered={filtered_by_class_thresh}, "
        f"tiny_filtered={filtered_tiny_crop})"
    )
    return valid, best_crop_by_track


# ── Temporal smoothing & windowing (matches training layout) ───────────────
def _smooth_track_frames(frames, window=SMOOTH_WINDOW):
    """Confidence-weighted majority vote over a local temporal window."""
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
    """Same windowing policy as run_tracking_new3.py::sliding_window_sequences."""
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
    """[Healthy_oh, Bleached_oh, Dead_oh, confidence] padded to SEQ_LEN."""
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
    """
    Reliability score: favors longer, higher-confidence, class-consistent tracks.
    Replaces naive 'longest track wins' which lets unstable long tracks dominate.
    """
    n = len(frames)
    mean_conf = float(np.mean([f["conf"] for f in frames]))
    cls_counts = Counter(f["class_id"] for f in frames)
    majority_frac = max(cls_counts.values()) / n
    effective_len = min(n, SEQ_LEN)
    return effective_len * mean_conf * majority_frac


def _classify_track(lstm_model, track_frames):
    """
    Run LSTM on sliding windows (training-matched), aggregate with confidence-weighted voting.
    Returns pred_idx, confidence, margin, aggregated_probs, attention_weights.
    """
    smoothed = _smooth_track_frames(track_frames)
    windows = _sliding_windows(smoothed, SEQ_LEN, STRIDE)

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


def _pick_crop_for_track(coral_id, pred_idx, best_crops, track_frames):
    """EigenCAM crop from the selected track, preferring predicted-class high-conf frame."""
    entry = best_crops.get(coral_id)
    if entry is not None:
        conf, crop_rgb, cls_id = entry
        if cls_id == pred_idx:
            return crop_rgb
        return crop_rgb

    # Fallback: highest-confidence frame matching predicted class in track metadata
    matching = [fr for fr in track_frames if fr["class_id"] == pred_idx]
    if matching:
        best_fr = max(matching, key=lambda f: f["conf"])
        _dbg(f"no stored crop for {coral_id}; using frame metadata conf={best_fr['conf']}")
    return entry[1] if entry else None


def _aggregate_track_predictions(track_results):
    """Quality-weighted vote across all analyzed tracks."""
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


def _is_low_confidence(confidence, margin):
    return confidence < LOW_CONF_THRESHOLD or margin < LOW_MARGIN_THRESHOLD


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
        target_layers = [yolo_nn.model[8]]
        _eigen_cam = EigenCAM(wrapped, target_layers)
        logger.info("Loaded YOLO weights from %s", YOLO_WEIGHTS)
    if _lstm_model is None:
        _lstm_model = _load_lstm()
        logger.info("Loaded LSTM weights from %s", LSTM_WEIGHTS)
    return _yolo_model, _lstm_model, _eigen_cam


def run_pipeline(video_path):
    """
    Runs the full pipeline on a video file.

    Returns dict with:
      predicted_class, confidence, confidence_margin, class_probabilities,
      low_confidence, warning (optional), tracks_analyzed, representative_track,
      eigencam_heatmap_base64, attention_weights
    """
    yolo_model, lstm_model, eigen_cam = _get_models()

    frames = _extract_frames(video_path)
    sequences, best_crops = _track_frames(yolo_model, frames)

    if not sequences:
        raise ValueError(
            "No coral detections with a stable track were found in this video. "
            "Try a clip with a clearly visible coral colony, stable lighting, and minimal motion blur."
        )

    track_results = []
    for coral_id, track_frames in sequences.items():
        quality = _track_quality_score(track_frames)
        pred_idx, conf, margin, agg_probs, attn = _classify_track(lstm_model, track_frames)
        track_results.append({
            "coral_id": coral_id,
            "quality": quality,
            "length": len(track_frames),
            "pred_idx": pred_idx,
            "confidence": conf,
            "margin": margin,
            "agg_probs": agg_probs,
            "attention": attn,
            "track_frames": track_frames,
        })

    # Representative track for attention viz + EigenCAM (best quality, not just longest).
    representative = max(track_results, key=lambda t: t["quality"])
    rep_id = representative["coral_id"]

    # Global prediction: quality-weighted across all tracks (robust when multiple colonies appear).
    pred_idx, confidence, margin, global_agg = _aggregate_track_predictions(track_results)
    predicted_class = CLASSES[pred_idx]
    attention_weights = representative["attention"]

    low_confidence = _is_low_confidence(confidence, margin)
    warning = None
    if low_confidence:
        warning = "Low confidence prediction – additional inspection recommended."

    _dbg(
        f"run_pipeline: {len(track_results)} track(s), rep={rep_id} "
        f"(quality={representative['quality']:.2f}, len={representative['length']}), "
        f"pred={predicted_class} conf={confidence:.4f} margin={margin:.4f}"
    )

    crop_rgb = _pick_crop_for_track(rep_id, pred_idx, best_crops, representative["track_frames"])
    if crop_rgb is None and best_crops:
        # Last resort: best crop from representative track only
        rep_crop = best_crops.get(rep_id)
        if rep_crop:
            crop_rgb = rep_crop[1]

    eigencam_b64 = None
    if crop_rgb is not None:
        try:
            overlay = _get_eigencam(eigen_cam, crop_rgb)
            ok, buf = cv2.imencode(".png", cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
            if ok:
                eigencam_b64 = base64.b64encode(buf.tobytes()).decode("ascii")
        except Exception:
            logger.exception("EigenCAM failed for track %s", rep_id)

    class_probabilities = {
        CLASSES[i]: float(global_agg[i]) for i in range(NUM_CLASSES)
    }

    return {
        "predicted_class": predicted_class,
        "confidence": confidence,
        "confidence_margin": margin,
        "class_probabilities": class_probabilities,
        "low_confidence": low_confidence,
        "warning": warning,
        "tracks_analyzed": len(track_results),
        "representative_track": rep_id,
        "eigencam_heatmap_base64": eigencam_b64,
        "attention_weights": attention_weights,
    }
