#!/usr/bin/env python3
"""
Generate demonstration-quality EigenCAM examples: one representative image per
coral health class (Healthy / Bleached / Dead), each showing a single dominant
colony with minimal clutter and well-localized activation.

Outputs:
  outputs/demo_eigencam/{healthy,bleached,dead}_original.png
  outputs/demo_eigencam/{healthy,bleached,dead}_detection.png
  outputs/demo_eigencam/{healthy,bleached,dead}_eigencam.png
  outputs/demo_eigencam/eigencam_demo_comparison.png
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.explainability.eigencam_localized import (  # noqa: E402
    CLASSES,
    generate_localized_eigencam,
    select_demo_quality_per_class,
)

MODEL_PATH = PROJECT_ROOT / "models" / "model" / "best.pt"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "demo_eigencam"
CLASS_ORDER = (0, 1, 2)  # Healthy, Bleached, Dead
CLASS_SLUG = {0: "healthy", 1: "bleached", 2: "dead"}

EXCLUDED_SAMPLES = {
    "healthy_sample.jpg", "healthy_sample.png",
    "bleached_sample.jpg", "dead_sample.jpg",
    "1-54-_jpg.rf.9cd921906e47df170746610da56de162.jpg",
    # previous outputs/eigencam/ (5-sample diverse run)
    "566_jpg.rf.6a949c9955fb2629fc24497a7696ad7a.jpg",
    "78_jpg.rf.964364e9c211758938f40c7eaed91ed9.jpg",
    "467_jpg.rf.2357d13d89b8a1bdc3b3c60d286b4c14.jpg",
    "927_jpg.rf.6ca9ffb7959614bdc4daf2f6442a188b.jpg",
    "kgl_B_174_png.rf.z7vV59OgEA0sVofVPGci_aug.jpg",
    # previous outputs/eigencam/ (per-class run, rejected here for oversized bboxes)
    "547_jpg.rf.a4156be0b4986e3eb79afefeafa494cf.jpg",
    "kgl_D_139_png.rf.17srubxZiCeZEM54bKwZ_bleach1.jpg",
    "coralvos_video75_00127_jpg.rf.5Dy9j02bGPwK6r6626o1.jpg",
    # visually a busy multi-colony reef scene (many separate pale coral heads
    # scattered across the frame) even though YOLO only ever detects one box in
    # it (checked down to conf=0.03) -- its crop-local localization_score (2.31)
    # scores even higher than the eventual pick, but the *source photo* violates
    # "single dominant colony / minimal clutter", which crop-local metrics can't see.
    "8_jpg.rf.98fc89dbc3b3c98feac5a455e5322fc5.jpg",
}

# filename -> row cutoff: some test images carry a stock-photo watermark bar
# baked into the bottom of the frame. Crop it off before running detection/CAM
# so the saved figures don't show it, in case this image is selected again.
KNOWN_WATERMARK_CROPS = {
    "627_jpg.rf.722f5f1ee7eb13b3684ba4e96de83429.jpg": 652,
}


def save_rgb(path: Path, image_rgb: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR))


def save_comparison_figure(rows: list[tuple[str, np.ndarray, np.ndarray, np.ndarray, object, float, float]], out_path: Path) -> None:
    n = len(rows)
    fig, axes = plt.subplots(n, 3, figsize=(12, 3.5 * n), dpi=300)
    if n == 1:
        axes = np.array([axes])

    col_titles = ("Original Image", "YOLO Detection", "EigenCAM Visualization")
    for col, title in enumerate(col_titles):
        axes[0, col].set_title(title, fontsize=12, fontweight="semibold", pad=8)

    for row_idx, (class_name, original_rgb, detection_rgb, overlay_rgb, result, area_frac, loc_score) in enumerate(rows):
        for col_idx, img in enumerate((original_rgb, detection_rgb, overlay_rgb)):
            ax = axes[row_idx, col_idx]
            ax.imshow(img)
            ax.axis("off")
            ax.set_frame_on(False)

        axes[row_idx, 0].text(
            0.02, 0.02,
            f"{class_name}\nConfidence: {result.confidence:.2f}  |  bbox: {area_frac:.0%} of frame",
            transform=axes[row_idx, 0].transAxes,
            fontsize=9, fontweight="semibold", color="white", va="bottom",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="black", alpha=0.6),
        )

    fig.subplots_adjust(wspace=0.03, hspace=0.08, top=0.96, bottom=0.02, left=0.01, right=0.99)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"YOLO weights not found: {MODEL_PATH}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    yolo = YOLO(str(MODEL_PATH))

    print("\n=== Searching test set for demo-quality single-colony examples ===\n")
    selected, rejections = select_demo_quality_per_class(yolo, PROJECT_ROOT, excluded_names=set(EXCLUDED_SAMPLES))

    for cls_id in CLASS_ORDER:
        if cls_id not in selected:
            print(f"[MISS] {CLASSES[cls_id]}: no candidate satisfied all quality gates.")
            print("       Sample rejection reasons:")
            for r in rejections[cls_id][:8]:
                print(f"         - {r}")
            print()

    if len(selected) < 3:
        missing = [CLASSES[c] for c in CLASS_ORDER if c not in selected]
        raise RuntimeError(
            f"Could not find a demo-quality example for: {', '.join(missing)}. "
            "See [MISS] messages above. No files were written for these classes."
        )

    comparison_rows = []
    for cls_id in CLASS_ORDER:
        cand = selected[cls_id]
        slug = CLASS_SLUG[cls_id]
        result = cand.result
        area_frac = cand.area_frac
        confidence = cand.confidence
        image_bgr = cv2.imread(str(cand.path))

        row_cutoff = KNOWN_WATERMARK_CROPS.get(cand.path.name)
        if row_cutoff is not None:
            image_bgr = image_bgr[:row_cutoff, :]
            result = generate_localized_eigencam(yolo, image_bgr)
            h, w = image_bgr.shape[:2]
            x1, y1, x2, y2 = result.bbox
            area_frac = ((x2 - x1) * (y2 - y1)) / float(w * h)
            confidence = result.confidence
            print(f"  [cropped {cand.path.name} to remove baked-in watermark bar]\n")

        original_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

        save_rgb(OUTPUT_DIR / f"{slug}_original.png", original_rgb)
        save_rgb(OUTPUT_DIR / f"{slug}_detection.png", result.detection_rgb)
        save_rgb(OUTPUT_DIR / f"{slug}_eigencam.png", result.overlay_rgb)

        print(f"{CLASSES[cls_id]}")
        print(f"  Image filename       : {cand.path.name}")
        print(f"  Predicted class      : {CLASSES.get(result.class_id, 'Unknown')}")
        print(f"  Confidence           : {confidence:.4f}")
        print(f"  Bounding box         : {result.bbox}  ({area_frac:.1%} of frame)")
        print(f"  CAM layer used       : model[{result.layer_index}] ({result.layer_name})")
        print(f"  Localization score   : {result.localization_score:.3f}")
        print(f"  Rejected candidates  : {sum(1 for r in rejections[cls_id])}")
        print()

        comparison_rows.append((CLASSES[cls_id], original_rgb, result.detection_rgb, result.overlay_rgb, result, area_frac, result.localization_score))

    comparison_path = OUTPUT_DIR / "eigencam_demo_comparison.png"
    save_comparison_figure(comparison_rows, comparison_path)
    print(f"Saved comparison figure: {comparison_path}")
    print(f"Saved {len(comparison_rows)} class triplets under: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
