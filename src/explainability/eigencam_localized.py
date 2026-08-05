"""
Localized EigenCAM for YOLOv8 coral detections.

Generates crop-only, threshold-normalized activation maps with controlled overlay
opacity suitable for publication and dashboard use.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
import torch
import torch.nn as nn
from pytorch_grad_cam import EigenCAM
from ultralytics import YOLO

CLASSES = {0: "Healthy", 1: "Bleached", 2: "Dead"}
DETECTION_COLORS = {
    0: (34, 197, 94),
    1: (251, 191, 36),
    2: (148, 163, 184),
}
DEFAULT_LAYER_CANDIDATES = (6, 7, 8, 9)
DEFAULT_OVERLAY_ALPHA = 0.40


class YOLOWrapper(nn.Module):
    """Return class-score tensor for EigenCAM (no gradient required)."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, x):
        preds = self.model(x)
        out = preds[0] if isinstance(preds, (list, tuple)) else preds
        return out[:, 4:, :].sum(dim=-1)


@dataclass
class DetectionResult:
    bbox: tuple[int, int, int, int]
    class_id: int
    confidence: float


@dataclass
class EigenCamResult:
    layer_index: int
    layer_name: str
    localization_score: float
    bbox: tuple[int, int, int, int]
    class_id: int
    confidence: float
    crop_rgb: np.ndarray
    cam_gray: np.ndarray
    overlay_rgb: np.ndarray
    detection_rgb: np.ndarray


def normalize_cam(
    cam: np.ndarray,
    low_pct: float = 5.0,
    high_pct: float = 92.0,
    activation_pct: float = 58.0,
) -> np.ndarray:
    """Percentile clip + threshold so weak background stays near zero."""
    cam = cam.astype(np.float32)
    lo, hi = np.percentile(cam, [low_pct, high_pct])
    if hi <= lo:
        hi = lo + 1e-6
    cam = np.clip((cam - lo) / (hi - lo), 0.0, 1.0)

    thresh = np.percentile(cam, activation_pct)
    cam = np.where(cam >= thresh, cam, 0.0)
    peak = cam.max()
    if peak > 0:
        cam = cam / peak
    return cam


def localization_score(cam: np.ndarray) -> float:
    """
    Prefer activations concentrated in the crop center, not on the border.
    Penalize heatmaps that activate on too much of the crop.
    """
    h, w = cam.shape
    margin = max(1, int(min(h, w) * 0.12))
    center = cam[margin : h - margin, margin : w - margin]
    border_mask = np.ones_like(cam, dtype=bool)
    border_mask[margin : h - margin, margin : w - margin] = False

    center_mean = float(center.mean()) if center.size else 0.0
    border_mean = float(cam[border_mask].mean()) if border_mask.any() else 0.0
    ratio = center_mean / (border_mean + 1e-6)

    active = cam > 0.15
    active_frac = float(active.mean())
    spread_penalty = abs(active_frac - 0.22) * 3.0
    border_penalty = max(0.0, border_mean - center_mean * 0.65) * 2.0
    return ratio - spread_penalty - border_penalty


def overlay_cam_on_image(
    image_rgb: np.ndarray,
    cam: np.ndarray,
    alpha: float = DEFAULT_OVERLAY_ALPHA,
) -> np.ndarray:
    """Blend a jet heatmap over the crop with fixed opacity."""
    cam_u8 = np.uint8(np.clip(cam, 0, 1) * 255)
    heatmap_bgr = cv2.applyColorMap(cam_u8, cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)
    base = image_rgb.astype(np.float32)
    heat = heatmap_rgb.astype(np.float32)
    mask = cam[..., None]
    effective_alpha = alpha * mask
    blended = base * (1.0 - effective_alpha) + heat * effective_alpha
    return np.clip(blended, 0, 255).astype(np.uint8)


def detect_best_coral(
    yolo: YOLO,
    image_bgr: np.ndarray,
    conf: float = 0.15,
) -> DetectionResult | None:
    results = yolo(image_bgr, imgsz=640, conf=conf, verbose=False)[0]
    boxes = results.boxes
    if boxes is None or len(boxes) == 0:
        return None

    confs = boxes.conf.cpu().numpy()
    best_i = int(np.argmax(confs))
    x1, y1, x2, y2 = map(int, boxes.xyxy[best_i].tolist())
    h, w = image_bgr.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    if x2 <= x1 or y2 <= y1:
        return None

    return DetectionResult(
        bbox=(x1, y1, x2, y2),
        class_id=int(boxes.cls[best_i]),
        confidence=float(confs[best_i]),
    )


def draw_detection(image_rgb: np.ndarray, det: DetectionResult) -> np.ndarray:
    out = image_rgb.copy()
    x1, y1, x2, y2 = det.bbox
    color = DETECTION_COLORS.get(det.class_id, (34, 211, 238))
    cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
    label = f"{CLASSES.get(det.class_id, 'Unknown')} {det.confidence:.2f}"
    cv2.putText(
        out,
        label,
        (x1, max(y1 - 8, 18)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        color,
        2,
        cv2.LINE_AA,
    )
    return out


def _prepare_crop(image_rgb: np.ndarray, bbox: tuple[int, int, int, int]) -> np.ndarray:
    x1, y1, x2, y2 = bbox
    crop = image_rgb[y1:y2, x1:x2]
    if crop.size == 0:
        raise ValueError("Empty crop from bounding box.")
    return crop


def _run_cam_on_crop(
    eigen_cam: EigenCAM,
    crop_rgb: np.ndarray,
    low_pct: float,
    high_pct: float,
    activation_pct: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    h, w = crop_rgb.shape[:2]
    resized = cv2.resize(crop_rgb, (640, 640))
    tensor = torch.from_numpy(resized.transpose(2, 0, 1)).float().unsqueeze(0) / 255.0
    raw = eigen_cam(input_tensor=tensor)[0]
    cam_640 = normalize_cam(raw, low_pct=low_pct, high_pct=high_pct, activation_pct=activation_pct)
    cam_640 = cv2.GaussianBlur(cam_640, (5, 5), 0)
    peak = cam_640.max()
    if peak > 0:
        cam_640 = cam_640 / peak
    cam = cv2.resize(cam_640, (w, h), interpolation=cv2.INTER_LINEAR)
    overlay = overlay_cam_on_image(crop_rgb, cam)
    return cam, overlay, cam_640


def build_eigen_cam(yolo_nn: nn.Module, layer_index: int) -> tuple[EigenCAM, str]:
    layer = yolo_nn.model[layer_index]
    layer_name = layer.__class__.__name__
    wrapped = YOLOWrapper(yolo_nn)
    eigen_cam = EigenCAM(wrapped, [layer])
    return eigen_cam, layer_name


def generate_localized_eigencam(
    yolo: YOLO,
    image_bgr: np.ndarray,
    layer_candidates: Iterable[int] = DEFAULT_LAYER_CANDIDATES,
    overlay_alpha: float = DEFAULT_OVERLAY_ALPHA,
) -> EigenCamResult:
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    det = detect_best_coral(yolo, image_bgr)
    if det is None:
        raise RuntimeError("No coral detection found.")

    crop_rgb = _prepare_crop(image_rgb, det.bbox)
    yolo_nn = yolo.model
    yolo_nn.eval()

    param_sets = [
        (5.0, 92.0, 58.0),
        (8.0, 90.0, 62.0),
        (10.0, 88.0, 65.0),
        (12.0, 85.0, 68.0),
    ]

    best: dict | None = None
    for layer_index in layer_candidates:
        eigen_cam, layer_name = build_eigen_cam(yolo_nn, layer_index)
        for low_pct, high_pct, activation_pct in param_sets:
            cam, overlay, _ = _run_cam_on_crop(
                eigen_cam, crop_rgb, low_pct, high_pct, activation_pct
            )
            score = localization_score(cam)
            if best is None or score > best["score"]:
                best = {
                    "score": score,
                    "layer_index": layer_index,
                    "layer_name": layer_name,
                    "cam": cam,
                    "overlay": overlay,
                    "low_pct": low_pct,
                    "high_pct": high_pct,
                    "activation_pct": activation_pct,
                }

    if best is None:
        raise RuntimeError("Failed to generate EigenCAM.")

    detection_rgb = draw_detection(image_rgb, det)
    return EigenCamResult(
        layer_index=best["layer_index"],
        layer_name=best["layer_name"],
        localization_score=best["score"],
        bbox=det.bbox,
        class_id=det.class_id,
        confidence=det.confidence,
        crop_rgb=crop_rgb,
        cam_gray=best["cam"],
        overlay_rgb=best["overlay"],
        detection_rgb=detection_rgb,
    )


def find_test_dataset_dirs(project_root: Path) -> tuple[Path, Path]:
    images_dir = project_root / "dataset" / "v1" / "final" / "test" / "images"
    labels_dir = project_root / "dataset" / "v1" / "final" / "test" / "labels"
    if not images_dir.is_dir():
        raise FileNotFoundError(f"Test images directory not found: {images_dir}")
    if not labels_dir.is_dir():
        raise FileNotFoundError(f"Test labels directory not found: {labels_dir}")
    return images_dir, labels_dir


def _label_classes(label_path: Path) -> set[int]:
    classes: set[int] = set()
    if not label_path.exists():
        return classes
    for line in label_path.read_text().splitlines():
        parts = line.strip().split()
        if parts:
            classes.add(int(float(parts[0])))
    return classes


def _image_for_label(images_dir: Path, stem: str) -> Path | None:
    for ext in (".jpg", ".jpeg", ".png", ".bmp"):
        candidate = images_dir / f"{stem}{ext}"
        if candidate.is_file():
            return candidate
    return None


def _is_excluded(path: Path, excluded_names: set[str]) -> bool:
    name = path.name.lower()
    if name in excluded_names:
        return True
    if "paper_dataset_samples" in str(path).lower():
        return True
    return False


def select_diverse_test_images(
    project_root: Path,
    count: int = 5,
    seed: int = 2026,
    excluded_names: set[str] | None = None,
) -> list[tuple[Path, set[int]]]:
    images_dir, labels_dir = find_test_dataset_dirs(project_root)
    excluded = excluded_names or set()
    excluded.update(
        {
            "healthy_sample.jpg",
            "healthy_sample.png",
            "bleached_sample.jpg",
            "dead_sample.jpg",
            "1-54-_jpg.rf.9cd921906e47df170746610da56de162.jpg",
        }
    )

    candidates: list[tuple[Path, set[int], str]] = []
    for label_file in labels_dir.glob("*.txt"):
        img_path = _image_for_label(images_dir, label_file.stem)
        if img_path is None or _is_excluded(img_path, excluded):
            continue
        cls_ids = _label_classes(label_file)
        if not cls_ids:
            continue
        parent_key = img_path.parent.name
        candidates.append((img_path, cls_ids, parent_key))

    if len(candidates) < count:
        raise RuntimeError(
            f"Need at least {count} eligible test images, found {len(candidates)}."
        )

    rng = random.Random(seed)
    by_class: dict[int, list[tuple[Path, set[int], str]]] = {0: [], 1: [], 2: []}
    for item in candidates:
        primary = min(item[1])
        if primary in by_class:
            by_class[primary].append(item)

    selected: list[tuple[Path, set[int]]] = []
    used_parents: set[str] = set()
    used_paths: set[Path] = set()

    for cls_id in (0, 1, 2):
        pool = by_class[cls_id][:]
        rng.shuffle(pool)
        for path, cls_ids, parent_key in pool:
            if path in used_paths:
                continue
            if parent_key in used_parents and len(selected) < count - 1:
                continue
            selected.append((path, cls_ids))
            used_paths.add(path)
            used_parents.add(parent_key)
            break
        if len(selected) >= count:
            break

    remaining = [c for c in candidates if c[0] not in used_paths]
    rng.shuffle(remaining)
    for path, cls_ids, parent_key in remaining:
        if len(selected) >= count:
            break
        if parent_key in used_parents:
            continue
        selected.append((path, cls_ids))
        used_paths.add(path)
        used_parents.add(parent_key)

    if len(selected) < count:
        for path, cls_ids, parent_key in remaining:
            if len(selected) >= count:
                break
            if path in used_paths:
                continue
            selected.append((path, cls_ids))
            used_paths.add(path)

    return selected[:count]
