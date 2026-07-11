"""
make_eigencam_composite.py

Arranges three EigenCAM images (Healthy, Bleached, Dead) into a single
horizontal composite figure for a Springer LNCS paper.

Matplotlib only. White background, equal-size panels, (a)(b)(c) labels in the
bottom-left corner of each panel, no borders/shadows. Exports 300 dpi.

USAGE:
  1. Edit the IMAGES list below with the actual paths to YOUR three EigenCAM
     PNGs (one per class). Order = (a) Healthy, (b) Bleached, (c) Dead.
  2. Run:  python3 make_eigencam_composite.py
  3. Output: eigencam_results.png
"""

import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import os
import sys

# ---- Image paths (confirmed from your gradcam_output folder) --------------
IMAGES = [
    os.path.expanduser("~/coral_project/gradcam_output/eigencam_healthy.png"),   # (a)
    os.path.expanduser("~/coral_project/gradcam_output/eigencam_bleached.png"),  # (b)
    os.path.expanduser("~/coral_project/gradcam_output/eigencam_dead.png"),      # (c)
]
LABELS = ["(a) Healthy", "(b) Bleached", "(c) Dead"]

# Layout: "vertical" stacks the three wide strips top-to-bottom (recommended
# for these ~4:1 aspect images -- keeps them readable in a two-column paper,
# matching Fig. 7/8/9 in your reference). "horizontal" = side by side.
LAYOUT = "vertical"
# --------------------------------------------------------------------------

# Fail loudly if a path is wrong, rather than producing a broken figure.
missing = [p for p in IMAGES if not os.path.exists(p)]
if missing:
    print("ERROR: these image paths were not found — fix the IMAGES list:")
    for m in missing:
        print("   ", m)
    print("\nTip: locate your files with")
    print('   find ~ -iname "*eigencam*.png" 2>/dev/null')
    sys.exit(1)

imgs = [mpimg.imread(p) for p in IMAGES]
n = len(imgs)

if LAYOUT == "vertical":
    # Three wide strips stacked top-to-bottom. Figure width fixed to a
    # two-column-friendly ~6 in; each row's height follows its aspect ratio.
    fig_w = 6.0
    row_heights = [fig_w * (img.shape[0] / img.shape[1]) for img in imgs]
    fig, axes = plt.subplots(n, 1, figsize=(fig_w, sum(row_heights)))
else:  # horizontal
    panel_w = 2.4
    fig_h = 2.6
    fig, axes = plt.subplots(1, n, figsize=(panel_w * n, fig_h))

for ax, img, label in zip(axes, imgs, LABELS):
    ax.imshow(img, aspect="equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    # Label in bottom-left corner, white text on a subtle dark rounded backing
    # so it stays readable over any heatmap colour.
    ax.text(
        0.01, 0.06, label,
        transform=ax.transAxes,
        fontsize=11, fontweight="bold",
        color="white", ha="left", va="bottom",
        bbox=dict(boxstyle="round,pad=0.2", facecolor="black",
                  edgecolor="none", alpha=0.6),
    )

fig.patch.set_facecolor("white")
if LAYOUT == "vertical":
    plt.subplots_adjust(hspace=0.06, left=0.01, right=0.99, top=0.99, bottom=0.01)
else:
    plt.subplots_adjust(wspace=0.04, left=0.01, right=0.99, top=0.99, bottom=0.01)

plt.savefig("eigencam_results.png", dpi=300, bbox_inches="tight",
            facecolor="white")
print(f"Saved -> eigencam_results.png  (layout={LAYOUT})")
