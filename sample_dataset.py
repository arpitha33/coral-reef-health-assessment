#!/usr/bin/env python3
"""
select_paper_dataset_samples.py

Selects one representative, non-augmented, quality-filtered image per class
(Healthy / Bleached / Dead) from the coral image dataset, copies the ORIGINAL
files unmodified into paper_dataset_samples/, and builds a horizontal contact
sheet (dataset_samples.png) with labels underneath.

Run from anywhere -- it searches ~/coral_project/dataset for data.yaml.
No original image is modified; the contact sheet is a separate rendered
composite, not a re-save of the source files.
"""

import os, glob, random, shutil, sys
import cv2

random.seed(42)  # reproducible pick -- change/remove the seed for a different sample

HOME = os.path.expanduser("~")
SEARCH_ROOT = os.path.join(HOME, "coral_project", "dataset")
OUT_DIR = os.path.join(HOME, "coral_project", "paper_dataset_samples")
CLASSES = {0: "healthy", 1: "bleached", 2: "dead"}
AUG_MARKERS = ["_aug", "aug_", "-aug", "augmented"]
MIN_RESOLUTION = 300        # px, minimum width/height -- quality proxy
BLUR_VAR_THRESHOLD = 80.0   # Laplacian variance; below this = likely blurry

PREFERRED_SOURCE = {
    "healthy": ["coralvos"],
    "bleached": ["noaa"],
    "dead": ["roboflow", "kaggle"],
}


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
    # standard YOLO convention: .../images/xxx.jpg -> .../labels/xxx.txt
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


def is_augmented(filename):
    lower = filename.lower()
    return any(m in lower for m in AUG_MARKERS)


def guess_source(filename):
    lower = filename.lower()
    for src in ["coralvos", "noaa", "pramukha", "roboflow", "kaggle", ".rf."]:
        if src in lower:
            return "roboflow" if src == ".rf." else src
    return "unknown"


def blur_variance(img_path):
    img = cv2.imread(img_path)
    if img is None:
        return None
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.Laplacian(gray, cv2.CV_64F).var()


def main():
    yaml_path = find_data_yaml(SEARCH_ROOT)
    if not yaml_path:
        print(f"ERROR: no data.yaml found under {SEARCH_ROOT}")
        print("Edit SEARCH_ROOT at the top of this script to point at the "
              "correct dataset location, then re-run.")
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
            print(f"  WARNING: could not resolve '{split_key}' path '{rel}' "
                  f"relative to {base_dir}")

    if not img_dirs:
        print("ERROR: no image directories resolved from data.yaml.")
        print("Inspect data.yaml manually and adjust this script's path logic.")
        sys.exit(1)

    print(f"Scanning {len(img_dirs)} image directories:")
    for d in img_dirs:
        print(f"  {d}")
    print()

    candidates = {name: [] for name in CLASSES.values()}
    total_scanned = 0
    total_aug_skipped = 0

    for d in img_dirs:
        for img_path in glob.glob(os.path.join(d, "*")):
            if not img_path.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            total_scanned += 1
            fname = os.path.basename(img_path)

            if is_augmented(fname):
                total_aug_skipped += 1
                continue

            label_path = label_path_for(img_path)
            classes_present = read_classes_in_label(label_path)
            if len(classes_present) != 1:
                continue  # skip multi-class / unlabeled images for a clean sample

            cls_id = next(iter(classes_present))
            cls_name = CLASSES.get(cls_id)
            if cls_name is None:
                continue

            candidates[cls_name].append(img_path)

    print(f"Scanned {total_scanned} images total, skipped {total_aug_skipped} "
          f"as augmented (filename marker match).\n")
    for name, paths in candidates.items():
        print(f"  {name}: {len(paths)} single-class, non-augmented candidates")

    os.makedirs(OUT_DIR, exist_ok=True)
    chosen = {}

    for cls_name, paths in candidates.items():
        if not paths:
            print(f"\nWARNING: no candidates found for class '{cls_name}' -- skipping.")
            continue

        quality_passed = []
        for p in paths:
            img = cv2.imread(p)
            if img is None:
                continue
            h, w = img.shape[:2]
            if min(h, w) < MIN_RESOLUTION:
                continue
            var = blur_variance(p)
            if var is None or var < BLUR_VAR_THRESHOLD:
                continue
            quality_passed.append(p)

        print(f"\n{cls_name}: {len(quality_passed)} of {len(paths)} candidates "
              f"passed quality filter (min resolution {MIN_RESOLUTION}px, "
              f"blur variance >= {BLUR_VAR_THRESHOLD})")

        pool = quality_passed if quality_passed else paths
        if not quality_passed:
            print(f"  (none passed strict quality filter -- falling back to "
                  f"all {len(paths)} non-augmented candidates)")

        preferred = PREFERRED_SOURCE.get(cls_name, [])
        preferred_matches = [p for p in pool
                              if guess_source(os.path.basename(p)) in preferred]
        final_pool = preferred_matches if preferred_matches else pool
        if preferred_matches:
            print(f"  {len(preferred_matches)} match preferred source "
                  f"{preferred} -- selecting from these")
        else:
            print(f"  none matched preferred source {preferred} (heuristic "
                  f"filename guess) -- selecting from all {len(pool)} "
                  f"quality-passed candidates instead")

        pick = random.choice(final_pool)
        chosen[cls_name] = pick
        print(f"  -> SELECTED: {pick}")
        print(f"     (guessed source: {guess_source(os.path.basename(pick))} "
              f"-- heuristic, verify visually)")

    print(f"\n{'='*60}\nCopying selected ORIGINAL files (unmodified) to {OUT_DIR}\n{'='*60}")
    for cls_name, src_path in chosen.items():
        ext = os.path.splitext(src_path)[1]
        dst_path = os.path.join(OUT_DIR, f"{cls_name}_sample{ext}")
        shutil.copy2(src_path, dst_path)  # copy2 preserves file bytes + metadata
        print(f"  {src_path}\n    -> {dst_path}")

    print(f"\nBuilding contact sheet (separate rendered composite -- "
          f"originals above are untouched)...")
    import matplotlib.pyplot as plt
    import matplotlib.image as mpimg

    order = ["healthy", "bleached", "dead"]
    display_names = {"healthy": "Healthy", "bleached": "Bleached", "dead": "Dead"}
    imgs = [(c, mpimg.imread(chosen[c])) for c in order if c in chosen]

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

    print(f"\n{'='*60}")
    print("DONE. Before using these in the paper:")
    print("  1. Open paper_dataset_samples/ and visually confirm each image")
    print("     genuinely looks like a clear, representative example of its")
    print("     class -- this script can't judge that the way you can.")
    print("  2. Check the 'guessed source' lines above -- they're filename")
    print("     heuristics, not verified ground truth.")
    print("  3. Re-run (or change the random seed) if any pick looks wrong.")
    print("=" * 60)


if __name__ == "__main__":
    main()
