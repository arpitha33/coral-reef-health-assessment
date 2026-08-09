#!/usr/bin/env python3
"""
select_paper_dataset_samples.py (v3 -- fixes mismatched-extension crash)

Fix vs v2: some dataset files have the WRONG extension (e.g. named .png
but actually JPEG content, or vice versa). This crashed mpimg.imread with
"SyntaxError: not a PNG file" because it trusted the extension. v3 uses
PIL's content-based format detection (not filename) everywhere -- both
when renaming the copied samples and when building the contact sheet.
"""

import os, glob, random, shutil, sys, re
import cv2
import numpy as np
from PIL import Image

HOME = os.path.expanduser("~")
SEARCH_ROOT = os.path.join(HOME, "coral_project", "data", "raw", "dataset")
OUT_DIR = os.path.join(HOME, "coral_project", "paper_dataset_samples")
CLASSES = {0: "healthy", 1: "bleached", 2: "dead"}
MIN_RESOLUTION = 200

VARIANT_PATTERN = re.compile(r"-\d+-_(jpg|png|jpeg)", re.IGNORECASE)


def find_data_yaml(root):
    hits = glob.glob(os.path.join(root, "**", "data.yaml"), recursive=True)
    return hits[0] if hits else None


def load_yaml(path):
    import yaml
    with open(path) as f:
        return yaml.safe_load(f)


def resolve_img_dir(base_dir, rel_path):
    candidate = os.path.normpath(os.path.join(base_dir, rel_path))
    return candidate if os.path.isdir(candidate) else None


def label_path_for(img_path):
    parts = img_path.split(os.sep)
    if "images" in parts:
        idx = parts.index("images")
        parts[idx] = "labels"
        return os.path.splitext(os.sep.join(parts))[0] + ".txt"
    return os.path.splitext(img_path)[0] + ".txt"


def read_classes_in_label(label_path):
    if not os.path.exists(label_path):
        return set()
    classes = set()
    with open(label_path) as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    classes.add(int(line.split()[0]))
                except ValueError:
                    pass
    return classes


def is_augmented_variant(filename):
    return bool(VARIANT_PATTERN.search(filename))


def base_key(filename):
    name = filename.lower()
    name = re.sub(r"\.rf\.[a-f0-9]+", "", name)
    name = re.sub(r"-\d+-", "-", name)
    return os.path.splitext(name)[0]




def colorfulness(path):
    """Hasler-Susstrunk colorfulness metric. Low values = grayscale or
    heavily desaturated image -- filters out scan artifacts / non-photo
    images that shouldn't represent a coral class."""
    img = cv2.imread(path)
    if img is None:
        return 0.0
    b, g, r = cv2.split(img.astype('float32'))
    rg = abs(r - g)
    yb = abs(0.5 * (r + g) - b)
    return ((rg.std()**2 + yb.std()**2)**0.5) + 0.3 * ((rg.mean()**2 + yb.mean()**2)**0.5)




def colorfulness(path):
    """Hasler-Susstrunk colorfulness metric. Low values = grayscale or
    heavily desaturated image -- filters out scan artifacts / non-photo
    images that shouldn't represent a coral class."""
    img = cv2.imread(path)
    if img is None:
        return 0.0
    b, g, r = cv2.split(img.astype('float32'))
    rg = abs(r - g)
    yb = abs(0.5 * (r + g) - b)
    return ((rg.std()**2 + yb.std()**2)**0.5) + 0.3 * ((rg.mean()**2 + yb.mean()**2)**0.5)


def real_extension(path):
    """Detects the ACTUAL image format from file content, ignoring the
    filename's extension -- fixes files that are mislabeled (e.g. named
    .png but actually JPEG bytes)."""
    try:
        with Image.open(path) as im:
            fmt = im.format  # e.g. 'JPEG', 'PNG'
        return {"JPEG": ".jpg", "PNG": ".png"}.get(fmt, ".jpg")
    except Exception:
        return None  # unreadable / corrupt file


def load_image_rgb(path):
    """Content-based image loading for the contact sheet -- avoids
    matplotlib's extension-based plugin dispatch that crashed on
    mismatched extensions."""
    with Image.open(path) as im:
        return np.array(im.convert("RGB"))


def main():
    yaml_path = find_data_yaml(SEARCH_ROOT)
    if not yaml_path:
        print(f"ERROR: no data.yaml found under {SEARCH_ROOT}")
        sys.exit(1)

    print(f"Using data.yaml: {yaml_path}")
    cfg = load_yaml(yaml_path)
    base_dir = os.path.dirname(yaml_path)

    img_dirs = []
    for split_key in ["train", "val", "test"]:
        rel = cfg.get(split_key)
        if not rel:
            continue
        resolved = resolve_img_dir(base_dir, rel)
        if resolved:
            img_dirs.append(resolved)
        else:
            print(f"  WARNING: could not resolve '{split_key}' path '{rel}'")

    if not img_dirs:
        print("ERROR: no image directories resolved from data.yaml.")
        sys.exit(1)

    print(f"Scanning {len(img_dirs)} image directories:")
    for d in img_dirs:
        print(f"  {d}")
    print()

    candidates = {name: {} for name in CLASSES.values()}
    total_scanned = 0
    total_variant_skipped = 0
    total_unreadable = 0

    for d in img_dirs:
        for img_path in glob.glob(os.path.join(d, "*")):
            if not img_path.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            total_scanned += 1
            fname = os.path.basename(img_path)

            if is_augmented_variant(fname):
                total_variant_skipped += 1
                continue

            # Skip files that are genuinely unreadable/corrupt up front
            if real_extension(img_path) is None:
                total_unreadable += 1
                continue

            label_path = label_path_for(img_path)
            classes_present = read_classes_in_label(label_path)
            if len(classes_present) != 1:
                continue

            cls_id = next(iter(classes_present))
            cls_name = CLASSES.get(cls_id)
            if cls_name is None:
                continue

            key = base_key(fname)
            candidates[cls_name].setdefault(key, img_path)

    print(f"Scanned {total_scanned} images, skipped {total_variant_skipped} "
          f"augmentation-variant files, {total_unreadable} unreadable/corrupt files.\n")
    for name, d in candidates.items():
        print(f"  {name}: {len(d)} unique, non-variant candidates")

    os.makedirs(OUT_DIR, exist_ok=True)
    chosen = {}

    for cls_name, cand_dict in candidates.items():
        paths = list(cand_dict.values())
        if not paths:
            print(f"\nWARNING: no candidates for '{cls_name}' -- skipping.")
            continue

        quality_passed = []
        color_rejected = 0
        for p in paths:
            img = cv2.imread(p)
            if img is None:
                continue
            h, w = img.shape[:2]
            if min(h, w) < MIN_RESOLUTION:
                continue
            if colorfulness(p) < 12.0:
                color_rejected += 1
                continue
            quality_passed.append(p)
        if color_rejected:
            print(f'  ({color_rejected} candidates rejected as grayscale/low-color)')

        pool = quality_passed if quality_passed else paths
        pick = random.choice(pool)
        chosen[cls_name] = pick
        print(f"\n{cls_name}: {len(pool)} candidates after quality floor -> "
              f"SELECTED {pick}")

    print(f"\n{'='*60}\nCopying selected ORIGINAL files (unmodified) to {OUT_DIR}\n{'='*60}")
    for cls_name, src_path in chosen.items():
        ext = real_extension(src_path) or os.path.splitext(src_path)[1]
        dst_path = os.path.join(OUT_DIR, f"{cls_name}_sample{ext}")
        shutil.copy2(src_path, dst_path)  # copies exact original bytes; only the
                                            # DESTINATION filename's extension is
                                            # corrected to match real content
        print(f"  {src_path}\n    -> {dst_path}  (real format: {ext})")

    print("\nBuilding contact sheet (content-based loading, extension-safe)...")
    import matplotlib.pyplot as plt

    order = ["healthy", "bleached", "dead"]
    display_names = {"healthy": "Healthy", "bleached": "Bleached", "dead": "Dead"}
    imgs = [(c, load_image_rgb(chosen[c])) for c in order if c in chosen]

    if not imgs:
        print("No images available to build the contact sheet.")
        sys.exit(1)

    n = len(imgs)
    fig, axes = plt.subplots(1, n, figsize=(4 * n, 4.5))
    if n == 1:
        axes = [axes]
    for ax, (cls_name, img) in zip(axes, imgs):
        ax.imshow(img, aspect="equal")
        ax.set_xticks([]); ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_xlabel(display_names[cls_name], fontsize=13, fontweight="bold")

    fig.patch.set_facecolor("white")
    plt.subplots_adjust(wspace=0.06, left=0.02, right=0.98, top=0.98, bottom=0.1)
    out_path = os.path.join(HOME, "coral_project", "dataset_samples.png")
    plt.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    print(f"Saved -> {out_path}")

    print(f"\nDONE.")


if __name__ == "__main__":
    main()
