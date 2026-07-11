"""
verify_paper_numbers.py

Directly checks the dataset-composition claims in the paper-summary against
the actual data on disk -- does NOT re-run training (that was already
independently reproduced earlier: lstm_final_demo.py gave 82.50%/0.793 on
a second run, matching the original session's transcript exactly). This
script verifies everything that can be checked WITHOUT retraining:

  1. Split sizes (train=220, val=61, test=80) and per-class counts within
     each split, against the exact numbers in the paper summary.
  2. Which videos landed in which split, against the claimed video lists.
  3. Prints PASS/FAIL per check so nothing needs to be trusted by eye.

Does NOT verify (can't be checked by code, listed here so it's not
forgotten): the video8 visual-inspection finding (that was a human
judgment call looking at frames, not a computed metric) and the
GroupKFold numbers (would require re-running that script, not done here).
"""

import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DATASET_PATH = REPO_ROOT / "data" / "sequences" / "lstm_dataset_expanded.json"
CLASSES = {0: "Healthy", 1: "Bleached", 2: "Dead"}

# Same VIDEO_SPLIT as lstm_final_demo.py -- duplicated here on purpose so
# this verification doesn't depend on that file being unchanged.
VIDEO_SPLIT = {
    'coralvos_video107': 'test', 'coralvos_video88': 'test', 'coralvos_video8': 'test',
    'coralvos_video25': 'val', 'coralvos_video29': 'val', 'coralvos_video22': 'val',
    'yt_bleached_bleached3': 'val',
    'coralvos_video75': 'train', 'coralvos_video79': 'train', 'coralvos_video14': 'train',
    'coralvos_video26': 'train', 'coralvos_video15': 'train',
    'coralvos_video95_bleached': 'train', 'coralvos_video95_dead': 'train',
    'yt_bleached_bleached1': 'train', 'yt_bleached_bleached2': 'train',
    'yt_dead_dead1': 'train', 'yt_dead_dead2': 'train', 'yt_dead_dead4': 'train',
}

# Claims from the paper summary -- what we're checking against.
EXPECTED = {
    'test':  {'n': 80,  'Healthy': 27, 'Bleached': 33, 'Dead': 20,
              'videos': {'coralvos_video107', 'coralvos_video88', 'coralvos_video8'}},
    'val':   {'n': 61,  'Healthy': 22, 'Bleached': 36, 'Dead': 3,
              'videos': {'coralvos_video25', 'coralvos_video29', 'coralvos_video22',
                         'yt_bleached_bleached3'}},
    'train': {'n': 220, 'Healthy': 113, 'Bleached': 39, 'Dead': 68,
              'videos': {'coralvos_video75', 'coralvos_video79', 'coralvos_video14',
                         'coralvos_video26', 'coralvos_video15',
                         'coralvos_video95_bleached', 'coralvos_video95_dead',
                         'yt_bleached_bleached1', 'yt_bleached_bleached2',
                         'yt_dead_dead1', 'yt_dead_dead2', 'yt_dead_dead4'}},
}


def check(label, actual, expected):
    status = "PASS" if actual == expected else "FAIL"
    print(f"  [{status}] {label}: actual={actual}  expected={expected}")
    return status == "PASS"


def main():
    if not os.path.exists(DATASET_PATH):
        print(f"ERROR: dataset not found at {DATASET_PATH}")
        print("Edit DATASET_PATH at the top of this script if it lives elsewhere.")
        sys.exit(1)

    data = json.load(open(DATASET_PATH))
    y_raw = data['y']
    y = [v.index(1) if isinstance(v, (list, tuple)) else int(v) for v in y_raw]
    meta = data['meta']
    videos = [m['video'] for m in meta]

    unknown = set(videos) - set(VIDEO_SPLIT.keys())
    if unknown:
        print(f"ERROR: dataset contains videos not in VIDEO_SPLIT: {unknown}")
        print("This means the dataset on disk does not match the 19-video setup")
        print("described in the paper summary -- check which JSON file this is.")
        sys.exit(1)

    all_pass = True
    print(f"Loaded: {DATASET_PATH}")
    print(f"Total sequences in file: {len(y)}\n")

    for split in ['train', 'val', 'test']:
        idx = [i for i, v in enumerate(videos) if VIDEO_SPLIT[v] == split]
        split_videos = set(videos[i] for i in idx)
        split_y = [y[i] for i in idx]
        counts = {CLASSES[c]: split_y.count(c) for c in (0, 1, 2)}

        print(f"=== {split.upper()} ===")
        all_pass &= check(f"{split} total n", len(idx), EXPECTED[split]['n'])
        for cls_name in ['Healthy', 'Bleached', 'Dead']:
            all_pass &= check(f"{split} {cls_name} count", counts[cls_name],
                               EXPECTED[split][cls_name])
        all_pass &= check(f"{split} video set", split_videos, EXPECTED[split]['videos'])
        print()

    print("=" * 60)
    if all_pass:
        print("ALL CHECKS PASSED -- dataset composition matches the paper summary exactly.")
    else:
        print("SOME CHECKS FAILED -- see [FAIL] lines above before using these numbers "
              "in the paper.")
    print("=" * 60)

    print("\nNOT verified by this script (can't be checked by code):")
    print("  - video8 visual-inspection finding (human judgment on frame content)")
    print("  - GroupKFold numbers (64.2%/63.8%) -- would need re-running that script")
    print("  - The 82.50%/0.793 headline result itself -- already independently")
    print("    reproduced earlier this session via lstm_final_demo.py (separate run,")
    print("    matched the original transcript's numbers exactly)")


if __name__ == '__main__':
    main()
