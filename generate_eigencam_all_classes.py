#!/usr/bin/env python3
"""
Generate one high-confidence localized EigenCAM example per coral health class
(Healthy / Bleached / Dead) from the test set.

Outputs:
  outputs/eigencam/{healthy,bleached,dead}_original.png
  outputs/eigencam/{healthy,bleached,dead}_detection.png
  outputs/eigencam/{healthy,bleached,dead}_eigencam.png
  outputs/eigencam/eigencam_all_classes.png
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
    select_high_confidence_per_class,
)

MODEL_PATH = PROJECT_ROOT / "models" / "model" / "best.pt"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "eigencam"
CLASS_ORDER = (0, 1, 2)  # Healthy, Bleached, Dead
CLASS_SLUG = {0: "healthy", 1: "bleached", 2: "dead"}

PREVIOUSLY_USED_SAMPLES = {
    "healthy_sample.jpg", "healthy_sample.png",
    "bleached_sample.jpg", "dead_sample.jpg",
    "1-54-_jpg.rf.9cd921906e47df170746610da56de162.jpg",
    "566_jpg.rf.6a949c9955fb2629fc24497a7696ad7a.jpg",
    "78_jpg.rf.964364e9c211758938f40c7eaed91ed9.jpg",
    "467_jpg.rf.2357d13d89b8a1bdc3b3c60d286b4c14.jpg",
    "927_jpg.rf.6ca9ffb7959614bdc4daf2f6442a188b.jpg",
    "kgl_B_174_png.rf.z7vV59OgEA0sVofVPGci_aug.jpg",
}


def save_rgb(path: Path, image_rgb: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR))


def save_comparison_figure(rows: list[tuple[str, np.ndarray, np.ndarray, np.ndarray, object]], out_path: Path) -> None:
    n = len(rows)
    fig, axes = plt.subplots(n, 3, figsize=(12, 3.5 * n), dpi=300)
    if n == 1:
        axes = np.array([axes])

    col_titles = ("Original Image", "YOLO Detection", "EigenCAM Visualization")
    for col, title in enumerate(col_titles):
        axes[0, col].set_title(title, fontsize=12, fontweight="semibold", pad=8)

    for row_idx, (class_name, original_rgb, detection_rgb, overlay_rgb, result) in enumerate(rows):
        for col_idx, img in enumerate((original_rgb, detection_rgb, overlay_rgb)):
            ax = axes[row_idx, col_idx]
            ax.imshow(img)
            ax.axis("off")
            ax.set_frame_on(False)

        axes[row_idx, 0].text(
            0.02, 0.02,
            f"{class_name}\nConfidence: {result.confidence:.2f}",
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

    print("\n=== Searching test set for one high-confidence image per class ===\n")
    selected, misses = select_high_confidence_per_class(
        yolo, PROJECT_ROOT, excluded_names=set(PREVIOUSLY_USED_SAMPLES)
    )

    for cls_id, miss in misses.items():
        print(f"[MISS] {CLASSES[cls_id]}: {miss.reason}\n")

    if len(selected) < 3:
        missing = [CLASSES[c] for c in CLASS_ORDER if c not in selected]
        raise RuntimeError(
            f"Could not find a confident example for: {', '.join(missing)}. "
            "See [MISS] messages above for details. No files were written for these classes."
        )

    comparison_rows = []
    for cls_id in CLASS_ORDER:
        image_path = selected[cls_id]
        slug = CLASS_SLUG[cls_id]
        image_bgr = cv2.imread(str(image_path))
        result = generate_localized_eigencam(yolo, image_bgr)
        original_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

        save_rgb(OUTPUT_DIR / f"{slug}_original.png", original_rgb)
        save_rgb(OUTPUT_DIR / f"{slug}_detection.png", result.detection_rgb)
        save_rgb(OUTPUT_DIR / f"{slug}_eigencam.png", result.overlay_rgb)

        print(f"{CLASSES[cls_id]}")
        print(f"  Image filename     : {image_path.name}")
        print(f"  Predicted class    : {CLASSES.get(result.class_id, 'Unknown')}")
        print(f"  Confidence         : {result.confidence:.4f}")
        print(f"  Bounding box       : {result.bbox}")
        print(f"  CAM layer used     : model[{result.layer_index}] ({result.layer_name})")
        print(f"  Localization score : {result.localization_score:.3f}")
        print()

        comparison_rows.append((CLASSES[cls_id], original_rgb, result.detection_rgb, result.overlay_rgb, result))

    comparison_path = OUTPUT_DIR / "eigencam_all_classes.png"
    save_comparison_figure(comparison_rows, comparison_path)
    print(f"Saved comparison figure: {comparison_path}")
    print(f"Saved {len(comparison_rows)} class triplets under: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
