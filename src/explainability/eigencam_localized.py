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
# model[6] used to be hardcoded as "the" localization layer everywhere
# (including live inference -- see backend/pipeline.py), chosen from a
# one-off comparison against only model[7]. That does not generalize: on
# real coral crops -- especially wide/near-full-frame boxes from live video
# tracks, where the colony fills most of the box and the strongest
# high-contrast edges are the coral/rock and coral/water boundaries --
# model[6]'s top eigenvector often locks onto those border edges instead of
# the coral tissue (localization_score goes *negative*, i.e. border-heavy),
# while model[5] concentrates correctly on the tissue. Which layer wins
# varies by crop (measured model[5]/[6]/[7]/[8] each winning on different
# real demo clips), so model[5] is added to the search space rather than
# swapped in as a new fixed default -- the fix is picking per-crop via
# localization_score, not guessing a single "right" layer again.
DEFAULT_LAYER_CANDIDATES = (5, 6, 7, 8, 9)
DEFAULT_OVERLAY_ALPHA = 0.40
DEFAULT_SCORE_PARAM_SETS = (
    (5.0, 92.0, 58.0),
    (8.0, 90.0, 62.0),
    (10.0, 88.0, 65.0),
    (12.0, 85.0, 68.0),
)

# Full-spectrum display parameters (Task: complete blue->green->yellow->red
# heatmap, no hard zeroing). Tuned so background stays predominantly blue while
# the strongest coral-tissue activation still reads clearly as yellow/red.
FULL_SPECTRUM_LOW_PCT = 2.0
FULL_SPECTRUM_HIGH_PCT = 98.0
FULL_SPECTRUM_GAMMA = 1.6
FULL_SPECTRUM_ALPHA = 0.45
FULL_SPECTRUM_FLOOR_ALPHA = 0.15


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
    """Percentile clip for contrast, then threshold relative to the CAM's own peak.

    `activation_pct` used to be a percentile of the pixel distribution, which
    mathematically kept a fixed ~(100 - activation_pct)% of every crop "active"
    regardless of how peaked or diffuse the real activation was (measured at a
    constant ~38% active area across unrelated images). Thresholding at
    `activation_pct` percent of the CAM's own peak instead makes suppression
    adapt to the actual signal: peaky activations end up with a small hot
    region, diffuse ones get suppressed harder.
    """
    cam = cam.astype(np.float32)
    lo, hi = np.percentile(cam, [low_pct, high_pct])
    if hi <= lo:
        hi = lo + 1e-6
    cam = np.clip((cam - lo) / (hi - lo), 0.0, 1.0)

    peak = cam.max()
    thresh = (activation_pct / 100.0) * peak
    cam = np.where(cam >= thresh, cam, 0.0)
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


def normalize_cam_full_spectrum(
    cam: np.ndarray,
    low_pct: float = FULL_SPECTRUM_LOW_PCT,
    high_pct: float = FULL_SPECTRUM_HIGH_PCT,
    gamma: float = FULL_SPECTRUM_GAMMA,
) -> np.ndarray:
    """Continuous 0-1 activation map for the complete blue->red spectrum.

    Unlike `normalize_cam`, nothing is hard-thresholded to zero -- every pixel
    keeps a real (if small) value, so the jet colormap shows the full gradient
    (blue = low, green = moderate, yellow = high, red = highest) rather than a
    binary "hot island on an untouched photo" look. A gamma > 1 compresses
    weak/moderate activation further down (so background settles into the
    blue/cyan range) while genuine peaks -- already close to 1.0 after the
    percentile clip -- stay high enough to read as yellow/red.
    """
    cam = cam.astype(np.float32)
    lo, hi = np.percentile(cam, [low_pct, high_pct])
    if hi <= lo:
        hi = lo + 1e-6
    cam = np.clip((cam - lo) / (hi - lo), 0.0, 1.0)
    cam = np.power(cam, gamma)
    return cam


def overlay_cam_full_spectrum(
    image_rgb: np.ndarray,
    cam: np.ndarray,
    alpha: float = FULL_SPECTRUM_ALPHA,
    floor_alpha: float = FULL_SPECTRUM_FLOOR_ALPHA,
) -> np.ndarray:
    """Blend the complete jet spectrum over the image at a graduated opacity.

    Opacity ranges from `floor_alpha` (at cam=0, background) up to `alpha` (at
    cam=1, strongest activation) instead of 0 -> alpha. This keeps the low end
    visible as a light blue tint (so background reads as "predominantly blue",
    not literally untouched) while never approaching full opacity anywhere --
    the underlying photo (and coral texture) always still shows through.
    """
    cam_u8 = np.uint8(np.clip(cam, 0, 1) * 255)
    heatmap_bgr = cv2.applyColorMap(cam_u8, cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)
    base = image_rgb.astype(np.float32)
    heat = heatmap_rgb.astype(np.float32)
    effective_alpha = floor_alpha + (alpha - floor_alpha) * cam[..., None]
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


def build_eigen_cam(yolo_nn: nn.Module, layer_index: int) -> tuple[EigenCAM, str]:
    layer = yolo_nn.model[layer_index]
    layer_name = layer.__class__.__name__
    wrapped = YOLOWrapper(yolo_nn)
    eigen_cam = EigenCAM(wrapped, [layer])
    return eigen_cam, layer_name


def search_best_eigencam_for_crop(
    yolo_nn: nn.Module,
    crop_rgb: np.ndarray,
    layer_candidates: Iterable[int] = DEFAULT_LAYER_CANDIDATES,
    param_sets: Iterable[tuple[float, float, float]] = DEFAULT_SCORE_PARAM_SETS,
) -> dict:
    """Find the (target layer, scoring params) combo whose EigenCAM activation
    concentrates most on the crop's subject, per `localization_score`.

    Used for both the offline curated-sample scripts and live video inference
    (backend/pipeline.py) so both paths pick a layer per-crop instead of a
    single hardcoded layer that only fit whatever crop it was tuned on.

    The raw EigenCAM activation depends only on `crop_rgb` and the target
    layer -- not on the scoring-normalization params -- so it's computed once
    per candidate layer (the expensive forward pass) and every param set is
    scored against that same raw activation, instead of recomputing the
    forward pass per (layer, param) pair.
    """
    h, w = crop_rgb.shape[:2]
    resized = cv2.resize(crop_rgb, (640, 640))
    tensor = torch.from_numpy(resized.transpose(2, 0, 1)).float().unsqueeze(0) / 255.0

    best: dict | None = None
    for layer_index in layer_candidates:
        eigen_cam, layer_name = build_eigen_cam(yolo_nn, layer_index)
        raw = eigen_cam(input_tensor=tensor)[0]

        # Display cam: full blue->green->yellow->red spectrum, no hard
        # zeroing -- this is what actually gets shown/saved. Independent of
        # the scoring param sets below, so computed once per layer.
        display_640 = normalize_cam_full_spectrum(raw)
        display_640 = cv2.GaussianBlur(display_640, (5, 5), 0)
        display = cv2.resize(display_640, (w, h), interpolation=cv2.INTER_LINEAR)
        overlay = overlay_cam_full_spectrum(crop_rgb, display)

        for low_pct, high_pct, activation_pct in param_sets:
            # Scoring cam: hard-threshold style -- used only to rank
            # layer/param candidates via localization_score().
            cam_640 = normalize_cam(raw, low_pct=low_pct, high_pct=high_pct, activation_pct=activation_pct)
            cam_640 = cv2.GaussianBlur(cam_640, (5, 5), 0)
            peak = cam_640.max()
            if peak > 0:
                cam_640 = cam_640 / peak
            cam = cv2.resize(cam_640, (w, h), interpolation=cv2.INTER_LINEAR)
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
    return best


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

    best = search_best_eigencam_for_crop(yolo_nn, crop_rgb, layer_candidates)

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
    images_dir = project_root / "data" / "raw" / "dataset" / "v1" / "final" / "test" / "images"
    labels_dir = project_root / "data" / "raw" / "dataset" / "v1" / "final" / "test" / "labels"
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


@dataclass
class ClassSelectionMiss:
    class_id: int
    reason: str
    best_candidate: Path | None
    best_confidence: float | None
    best_predicted_class: int | None


def select_high_confidence_per_class(
    yolo: YOLO,
    project_root: Path,
    confidence_tiers: tuple[float, ...] = (0.80, 0.70, 0.60, 0.50, 0.40),
    excluded_names: set[str] | None = None,
    seed: int = 2026,
    max_candidates_per_class: int = 150,
) -> tuple[dict[int, Path], dict[int, ClassSelectionMiss]]:
    """
    For each coral health class, find one ground-truth-labeled test image whose
    top YOLO detection is confidently predicted as that same class, checked at
    progressively lower confidence tiers.

    Returns (selected, misses): `selected` maps class_id -> image path for
    classes matched at some tier; `misses` maps class_id -> ClassSelectionMiss
    explaining why no confident match was found (so a class is never silently
    dropped).
    """
    images_dir, labels_dir = find_test_dataset_dirs(project_root)
    excluded = set(excluded_names or set())

    by_class: dict[int, list[Path]] = {0: [], 1: [], 2: []}
    for label_file in labels_dir.glob("*.txt"):
        img_path = _image_for_label(images_dir, label_file.stem)
        if img_path is None or _is_excluded(img_path, excluded):
            continue
        cls_ids = _label_classes(label_file)
        for c in cls_ids:
            if c in by_class:
                by_class[c].append(img_path)

    rng = random.Random(seed)
    for c in by_class:
        rng.shuffle(by_class[c])

    selected: dict[int, Path] = {}
    misses: dict[int, ClassSelectionMiss] = {}

    for cls_id in (0, 1, 2):
        candidates = by_class[cls_id][:max_candidates_per_class]
        if not candidates:
            misses[cls_id] = ClassSelectionMiss(
                cls_id,
                f"No test images have ground-truth label '{CLASSES[cls_id]}'.",
                None, None, None,
            )
            continue

        detections: list[tuple[Path, DetectionResult]] = []
        for img_path in candidates:
            img_bgr = cv2.imread(str(img_path))
            if img_bgr is None:
                continue
            det = detect_best_coral(yolo, img_bgr, conf=0.15)
            if det is not None:
                detections.append((img_path, det))

        match: Path | None = None
        for tier in confidence_tiers:
            for img_path, det in detections:
                if det.class_id == cls_id and det.confidence >= tier:
                    match = img_path
                    break
            if match is not None:
                break

        if match is not None:
            selected[cls_id] = match
        elif detections:
            best_path, best_det = max(detections, key=lambda pd: pd[1].confidence)
            misses[cls_id] = ClassSelectionMiss(
                cls_id,
                (
                    f"No '{CLASSES[cls_id]}'-labeled test image (of {len(candidates)} checked) had "
                    f"a YOLO detection confidently predicted as '{CLASSES[cls_id]}' (checked down to "
                    f"confidence >= {min(confidence_tiers):.2f}). Best candidate: {best_path.name} -- "
                    f"predicted '{CLASSES.get(best_det.class_id, 'Unknown')}' at confidence "
                    f"{best_det.confidence:.2f}."
                ),
                best_path, best_det.confidence, best_det.class_id,
            )
        else:
            misses[cls_id] = ClassSelectionMiss(
                cls_id,
                (
                    f"No YOLO detections at all were found among {len(candidates)} "
                    f"'{CLASSES[cls_id]}'-labeled test images checked."
                ),
                None, None, None,
            )

    return selected, misses


@dataclass
class DemoCandidate:
    path: Path
    class_id: int
    confidence: float
    bbox: tuple[int, int, int, int]
    box_count: int
    area_frac: float
    aspect_ratio: float
    localization_score: float
    result: "EigenCamResult"


def _bbox_geometry_ok(
    bbox: tuple[int, int, int, int],
    image_shape: tuple[int, int],
    box_count: int,
    min_area_frac: float,
    max_area_frac: float,
    min_aspect: float,
    max_aspect: float,
    max_boxes: int,
) -> tuple[bool, float, float, str]:
    """Cheap geometric gate: single, compact, reasonably-shaped colony -- no oversized
    whole-reef boxes, no slivers, no crowded multi-colony scenes."""
    h, w = image_shape
    x1, y1, x2, y2 = bbox
    bw, bh = x2 - x1, y2 - y1
    area_frac = (bw * bh) / float(w * h)
    aspect = bw / max(bh, 1)

    if area_frac > max_area_frac:
        return False, area_frac, aspect, f"bbox covers {area_frac:.0%} of the frame (oversized / whole-reef box)"
    if area_frac < min_area_frac:
        return False, area_frac, aspect, f"bbox covers only {area_frac:.1%} of the frame (too small for clear texture)"
    if aspect < min_aspect or aspect > max_aspect:
        return False, area_frac, aspect, f"bbox aspect ratio {aspect:.2f} is too elongated for a single colony"
    if box_count > max_boxes:
        return False, area_frac, aspect, f"{box_count} coral colonies detected in-frame (cluttered background)"
    return True, area_frac, aspect, ""


def select_demo_quality_per_class(
    yolo: YOLO,
    project_root: Path,
    confidence_tiers: tuple[float, ...] = (0.80, 0.70, 0.60, 0.50),
    excluded_names: set[str] | None = None,
    seed: int = 2026,
    max_candidates_per_class: int = 300,
    max_eigencam_evals_per_class: int = 15,
    min_localization_score: float = 0.5,
    early_stop_score: float = 10.0,
    min_area_frac: float = 0.03,
    max_area_frac: float = 0.55,
    min_aspect: float = 0.33,
    max_aspect: float = 3.0,
    max_boxes: int = 3,
) -> tuple[dict[int, DemoCandidate], dict[int, list[str]]]:
    """
    Presentation/publication-quality selection: one high-confidence, single-colony,
    compactly-framed, well-localized example per class.

    Two-stage search per class:
      1. Cheap geometric + confidence gate over many candidates (bbox size/aspect,
         colony count, class match, confidence tier) -- rejects oversized "whole
         reef" boxes and cluttered multi-colony scenes before doing any CAM work.
      2. Full localized EigenCAM (existing multi-layer search) on the
         confidence-ranked survivors, keeping only the highest-`localization_score`
         candidate -- this is the same metric that already measures "activation
         concentrated on the object, not the border/background", so it directly
         enforces "strongest activation overlaps the coral" and rejects
         background-dominant or multi-blob activations.

    Returns (selected, rejections) where `rejections[cls_id]` lists why candidates
    were skipped, so a class is never silently dropped.
    """
    images_dir, labels_dir = find_test_dataset_dirs(project_root)
    excluded = set(excluded_names or set())

    by_class: dict[int, list[Path]] = {0: [], 1: [], 2: []}
    for label_file in labels_dir.glob("*.txt"):
        img_path = _image_for_label(images_dir, label_file.stem)
        if img_path is None or _is_excluded(img_path, excluded):
            continue
        cls_ids = _label_classes(label_file)
        for c in cls_ids:
            if c in by_class:
                by_class[c].append(img_path)

    rng = random.Random(seed)
    for c in by_class:
        rng.shuffle(by_class[c])

    selected: dict[int, DemoCandidate] = {}
    rejections: dict[int, list[str]] = {0: [], 1: [], 2: []}

    for cls_id in (0, 1, 2):
        candidates = by_class[cls_id][:max_candidates_per_class]
        geometry_survivors: list[tuple[Path, DetectionResult, int, float, float]] = []

        for img_path in candidates:
            img_bgr = cv2.imread(str(img_path))
            if img_bgr is None:
                continue
            results = yolo(img_bgr, imgsz=640, conf=0.15, verbose=False)[0]
            boxes = results.boxes
            if boxes is None or len(boxes) == 0:
                continue

            confs = boxes.conf.cpu().numpy()
            best_i = int(np.argmax(confs))
            x1, y1, x2, y2 = map(int, boxes.xyxy[best_i].tolist())
            h, w = img_bgr.shape[:2]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            if x2 <= x1 or y2 <= y1:
                continue

            det = DetectionResult(bbox=(x1, y1, x2, y2), class_id=int(boxes.cls[best_i]), confidence=float(confs[best_i]))
            box_count = len(boxes)

            if det.class_id != cls_id:
                rejections[cls_id].append(f"{img_path.name}: predicted '{CLASSES.get(det.class_id, 'Unknown')}', not '{CLASSES[cls_id]}'")
                continue
            if det.confidence < min(confidence_tiers):
                rejections[cls_id].append(f"{img_path.name}: confidence {det.confidence:.2f} below minimum tier {min(confidence_tiers):.2f}")
                continue

            ok, area_frac, aspect, reason = _bbox_geometry_ok(
                det.bbox, (h, w), box_count,
                min_area_frac, max_area_frac, min_aspect, max_aspect, max_boxes,
            )
            if not ok:
                rejections[cls_id].append(f"{img_path.name}: {reason}")
                continue

            geometry_survivors.append((img_path, det, box_count, area_frac, aspect))

        geometry_survivors.sort(key=lambda t: t[1].confidence, reverse=True)
        eval_pool = geometry_survivors[:max_eigencam_evals_per_class]

        best: DemoCandidate | None = None
        for img_path, det, box_count, area_frac, aspect in eval_pool:
            img_bgr = cv2.imread(str(img_path))
            result = generate_localized_eigencam(yolo, img_bgr)
            if result.class_id != cls_id:
                rejections[cls_id].append(
                    f"{img_path.name}: EigenCAM re-detection predicted '{CLASSES.get(result.class_id, 'Unknown')}'"
                )
                continue
            if result.localization_score < min_localization_score:
                rejections[cls_id].append(
                    f"{img_path.name}: localization_score {result.localization_score:.2f} below quality bar "
                    f"{min_localization_score:.2f} (activation not concentrated on the coral colony)"
                )
                continue
            candidate = DemoCandidate(
                path=img_path, class_id=cls_id, confidence=det.confidence, bbox=det.bbox,
                box_count=box_count, area_frac=area_frac, aspect_ratio=aspect,
                localization_score=result.localization_score, result=result,
            )
            if best is None or candidate.localization_score > best.localization_score:
                best = candidate
            if best.localization_score >= early_stop_score:
                # Good enough -- stop paying for more (expensive) multi-layer CAM
                # searches instead of exhaustively scoring the whole eval pool.
                break

        if best is not None:
            selected[cls_id] = best
        elif not geometry_survivors:
            rejections[cls_id].append(
                f"No image labeled '{CLASSES[cls_id]}' passed the geometry/confidence gate "
                f"(single compact colony, {min_area_frac:.0%}-{max_area_frac:.0%} of frame, <= {max_boxes} boxes)."
            )

    return selected, rejections
