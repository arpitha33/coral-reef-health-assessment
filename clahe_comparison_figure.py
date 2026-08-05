#!/usr/bin/env python3
"""
Publication-quality CLAHE before/after comparison for underwater coral images.

Outputs:
  outputs/clahe_comparison.png
  outputs/clahe_histogram_comparison.png
"""

from __future__ import annotations

import glob
import os
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_ROOT / "outputs"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

# Match inference pipeline settings (backend/pipeline.py)
CLAHE_CLIP_LIMIT = 2.0
CLAHE_TILE_GRID = (8, 8)


def apply_clahe(img_bgr: np.ndarray) -> np.ndarray:
    """Apply CLAHE to the L channel in LAB color space."""
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=CLAHE_CLIP_LIMIT, tileGridSize=CLAHE_TILE_GRID)
    l = clahe.apply(l)
    return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)


def candidate_search_roots() -> list[Path]:
    roots = [
        PROJECT_ROOT / "dataset",
        PROJECT_ROOT / "paper_dataset_samples",
        PROJECT_ROOT / "VIDEO",
        Path.home() / "coral_project" / "dataset",
        Path.home() / "coral_project" / "paper_dataset_samples",
    ]
    unique: list[Path] = []
    seen: set[Path] = set()
    for root in roots:
        resolved = root.resolve()
        if resolved.exists() and resolved not in seen:
            unique.append(resolved)
            seen.add(resolved)
    return unique


def score_image(path: Path) -> tuple[int, int, str]:
    """Prefer test-set images, then larger resolution, then stable name order."""
    path_str = str(path).lower()
    priority = 0
    if "/test/" in path_str or "\\test\\" in path_str:
        priority += 100
    if "paper_dataset_samples" in path_str:
        priority += 50
    if any(tag in path_str for tag in ("coral", "underwater", "reef")):
        priority += 10

    img = cv2.imread(str(path))
    if img is None:
        return (-1, 0, path.name)
    h, w = img.shape[:2]
    return (priority, w * h, path.name)


def find_sample_image() -> Path:
    candidates: list[Path] = []
    for root in candidate_search_roots():
        for ext in IMAGE_EXTENSIONS:
            candidates.extend(root.rglob(f"*{ext}"))

    candidates = sorted({p.resolve() for p in candidates if p.is_file()})
    if not candidates:
        raise FileNotFoundError(
            "No sample images found. Expected jpg/png/jpeg under dataset/ or paper_dataset_samples/."
        )

    ranked = sorted(candidates, key=score_image, reverse=True)
    for path in ranked:
        img = cv2.imread(str(path))
        if img is not None and min(img.shape[:2]) >= 128:
            return path

    raise FileNotFoundError("Found image paths, but none could be read with OpenCV.")


def bgr_to_rgb(img_bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)


def rgb_histograms(img_rgb: np.ndarray, bins: int = 256) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    hist_r, edges = np.histogram(img_rgb[:, :, 0].ravel(), bins=bins, range=(0, 256))
    hist_g, _ = np.histogram(img_rgb[:, :, 1].ravel(), bins=bins, range=(0, 256))
    hist_b, _ = np.histogram(img_rgb[:, :, 2].ravel(), bins=bins, range=(0, 256))
    centers = (edges[:-1] + edges[1:]) / 2
    return centers, hist_r, hist_g, hist_b


def save_comparison_figure(original_rgb: np.ndarray, clahe_rgb: np.ndarray, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), dpi=300)
    fig.suptitle(
        "Effect of CLAHE on Underwater Coral Images",
        fontsize=15,
        fontweight="bold",
        y=0.98,
    )

    titles = ("Original Underwater Image", "After CLAHE Enhancement")
    captions = (
        ("Low Contrast", "Poor Illumination"),
        ("Improved Visibility", "Enhanced Coral Texture"),
    )

    for ax, img, title, (cap1, cap2) in zip(axes, (original_rgb, clahe_rgb), titles, captions):
        ax.imshow(img)
        ax.set_title(title, fontsize=12, fontweight="semibold", pad=10)
        ax.axis("off")
        ax.text(
            0.5,
            -0.06,
            f"{cap1}\n{cap2}",
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=9.5,
            color="#334155",
        )

    for ax in axes:
        ax.set_frame_on(False)

    fig.subplots_adjust(top=0.88, bottom=0.08, wspace=0.04, left=0.01, right=0.99)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def save_histogram_figure(original_rgb: np.ndarray, clahe_rgb: np.ndarray, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=300)
    fig.suptitle("RGB Intensity Histograms Before and After CLAHE", fontsize=14, fontweight="bold", y=0.98)

    panel_titles = ("Original Image", "After CLAHE Enhancement")
    colors = ("#dc2626", "#16a34a", "#2563eb")
    channel_names = ("Red", "Green", "Blue")

    for ax, img_rgb, title in zip(axes, (original_rgb, clahe_rgb), panel_titles):
        x, hr, hg, hb = rgb_histograms(img_rgb)
        for hist, color, name in zip((hr, hg, hb), colors, channel_names):
            ax.plot(x, hist, color=color, linewidth=1.6, label=name)
        ax.set_title(title, fontsize=12, fontweight="semibold")
        ax.set_xlabel("Pixel Intensity")
        ax.set_ylabel("Frequency")
        ax.set_xlim(0, 255)
        ax.grid(True, alpha=0.25, linewidth=0.6)
        ax.legend(loc="upper right", frameon=True, fontsize=9)

    fig.subplots_adjust(top=0.86, bottom=0.14, wspace=0.22, left=0.07, right=0.98)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    sample_path = find_sample_image()
    original_bgr = cv2.imread(str(sample_path))
    if original_bgr is None:
        raise RuntimeError(f"Failed to read sample image: {sample_path}")

    clahe_bgr = apply_clahe(original_bgr)
    original_rgb = bgr_to_rgb(original_bgr)
    clahe_rgb = bgr_to_rgb(clahe_bgr)

    comparison_path = OUTPUT_DIR / "clahe_comparison.png"
    histogram_path = OUTPUT_DIR / "clahe_histogram_comparison.png"

    save_comparison_figure(original_rgb, clahe_rgb, comparison_path)
    save_histogram_figure(original_rgb, clahe_rgb, histogram_path)

    print(f"Sample image: {sample_path}")
    print(f"Saved comparison figure: {comparison_path}")
    print(f"Saved histogram figure: {histogram_path}")

    if os.environ.get("MPLBACKEND", "").lower() == "agg":
        return

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].imshow(original_rgb)
    axes[0].set_title("Original Underwater Image")
    axes[0].axis("off")
    axes[1].imshow(clahe_rgb)
    axes[1].set_title("After CLAHE Enhancement")
    axes[1].axis("off")
    fig.suptitle("Effect of CLAHE on Underwater Coral Images", fontsize=14, fontweight="bold")
    plt.tight_layout()
    try:
        plt.show()
    except Exception:
        pass


if __name__ == "__main__":
    main()
