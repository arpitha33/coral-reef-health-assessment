#!/usr/bin/env python3
"""
Generate localized EigenCAM visualizations on YOLO coral crops from the test set.

Outputs:
  outputs/eigencam/sample{N}_original.png
  outputs/eigencam/sample{N}_detection.png
  outputs/eigencam/sample{N}_eigencam.png
  outputs/eigencam/eigencam_comparison.png
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import cm
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.explainability.eigencam_localized import (  # noqa: E402
    CLASSES,
    generate_localized_eigencam,
    select_diverse_test_images,
)

MODEL_PATH = PROJECT_ROOT / "models" / "model" / "best.pt"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "eigencam"
SAMPLE_COUNT = 5


def save_rgb(path: Path, image_rgb: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR))


def cam_to_rgb(cam_gray: np.ndarray) -> np.ndarray:
    cam_u8 = np.uint8(np.clip(cam_gray, 0, 1) * 255)
    colored = plt.colormaps["jet"](cam_u8 / 255.0)[..., :3]
    return np.uint8(colored * 255)


def save_comparison_figure(
    rows: list[tuple[str, np.ndarray, np.ndarray, np.ndarray, object]],
    out_path: Path,
) -> None:
    n = len(rows)
    fig, axes = plt.subplots(n, 3, figsize=(12, 3.5 * n), dpi=300)
    if n == 1:
        axes = np.array([axes])

    col_titles = ("Original Image", "YOLO Detection", "EigenCAM Visualization")
    for col, title in enumerate(col_titles):
        axes[0, col].set_title(title, fontsize=12, fontweight="semibold", pad=8)

    for row_idx, (filename, original_rgb, detection_rgb, overlay_rgb, result) in enumerate(rows):
        images = (original_rgb, detection_rgb, overlay_rgb)
        for col_idx, img in enumerate(images):
            ax = axes[row_idx, col_idx]
            ax.imshow(img)
            ax.axis("off")
            ax.set_frame_on(False)

        cls_name = CLASSES.get(result.class_id, "Unknown")
        axes[row_idx, 0].text(
            0.02,
            0.02,
            f"{filename}\nDetected: {cls_name} ({result.confidence:.2f})",
            transform=axes[row_idx, 0].transAxes,
            fontsize=8,
            color="white",
            va="bottom",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="black", alpha=0.55),
        )

    fig.subplots_adjust(wspace=0.03, hspace=0.08, top=0.96, bottom=0.02, left=0.01, right=0.99)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"YOLO weights not found: {MODEL_PATH}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    samples = select_diverse_test_images(PROJECT_ROOT, count=SAMPLE_COUNT, seed=2026)
    yolo = YOLO(str(MODEL_PATH))

    comparison_rows = []
    print("\n=== Localized EigenCAM Generation ===\n")

    for idx, (image_path, gt_classes) in enumerate(samples, start=1):
        image_bgr = cv2.imread(str(image_path))
        if image_bgr is None:
            print(f"[sample{idx}] Could not read {image_path.name}")
            continue

        result = generate_localized_eigencam(yolo, image_bgr)
        original_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

        prefix = OUTPUT_DIR / f"sample{idx}"
        save_rgb(Path(f"{prefix}_original.png"), original_rgb)
        save_rgb(Path(f"{prefix}_detection.png"), result.detection_rgb)
        save_rgb(Path(f"{prefix}_eigencam.png"), result.overlay_rgb)

        gt = ", ".join(CLASSES[c] for c in sorted(gt_classes) if c in CLASSES)
        x1, y1, x2, y2 = result.bbox
        print(f"Sample {idx}")
        print(f"  Image filename     : {image_path.name}")
        print(f"  Ground-truth labels: {gt or 'unknown'}")
        print(f"  Predicted class    : {CLASSES.get(result.class_id, 'Unknown')}")
        print(f"  Confidence         : {result.confidence:.4f}")
        print(f"  Bounding box       : ({x1}, {y1}, {x2}, {y2})")
        print(f"  CAM layer used     : model[{result.layer_index}] ({result.layer_name})")
        print(f"  Localization score : {result.localization_score:.3f}")
        print()

        comparison_rows.append((image_path.name, original_rgb, result.detection_rgb, result.overlay_rgb, result))

    if not comparison_rows:
        raise RuntimeError("No EigenCAM samples were generated.")

    comparison_path = OUTPUT_DIR / "eigencam_comparison.png"
    save_comparison_figure(comparison_rows, comparison_path)
    print(f"Saved comparison figure: {comparison_path}")
    print(f"Saved {len(comparison_rows)} sample sets under: {OUTPUT_DIR}")

    if os.environ.get("MPLBACKEND", "").lower() != "agg":
        try:
            img = cv2.imread(str(comparison_path))
            if img is not None:
                plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
                plt.axis("off")
                plt.tight_layout()
                plt.show()
        except Exception:
            pass


if __name__ == "__main__":
    main()
