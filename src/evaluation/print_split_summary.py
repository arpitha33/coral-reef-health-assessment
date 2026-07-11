import json, sys
from collections import defaultdict, Counter
from pathlib import Path

# Usage: python3 print_split_summary.py [path_to_dataset.json]
# Defaults to lstm_dataset_expanded.json if no path given.
REPO_ROOT = Path(__file__).resolve().parents[2]
PATH = Path(sys.argv[1]) if len(sys.argv) > 1 else REPO_ROOT / "data" / "sequences" / "lstm_dataset_expanded.json"

CLASSES = {0: "Healthy", 1: "Bleached", 2: "Dead"}

# Known split membership (from project documentation).
# Videos not present in the loaded file simply won't show up below.
SPLIT_MAP = {
    # TRAIN
    "coralvos_video75": "TRAIN",
    "coralvos_video79": "TRAIN",
    "coralvos_video14": "TRAIN",
    "coralvos_video26": "TRAIN",
    "coralvos_video15": "TRAIN",
    "coralvos_video95_bleached": "TRAIN",
    "coralvos_video95_dead": "TRAIN",
    "yt_bleached_bleached1": "TRAIN",
    "yt_bleached_bleached2": "TRAIN",
    "yt_dead_dead1": "TRAIN",
    "yt_dead_dead2": "TRAIN",
    "yt_dead_dead4": "TRAIN",
    # VAL
    "coralvos_video25": "VAL",
    "coralvos_video29": "VAL",
    "coralvos_video22": "VAL",
    "yt_bleached_bleached3": "VAL",
    # TEST (old + new candidates -- whichever are present in the file will show)
    "coralvos_video8": "TEST",
    "coralvos_video107": "TEST",
    "coralvos_video88": "TEST",
    "coralvos_video35": "TEST",
    "coralvos_video120": "TEST",
    "coralvos_video27": "TEST",
}

with open(PATH) as f:
    data = json.load(f)

y, meta = data["y"], data["meta"]

# video -> list of labels
video_labels = defaultdict(list)
for i, m in enumerate(meta):
    video_labels[m["video"]].append(y[i])

# split -> class -> video -> count
table = defaultdict(lambda: defaultdict(lambda: defaultdict(int)))
unmapped = []

for video, labels in video_labels.items():
    split = SPLIT_MAP.get(video)
    if split is None:
        unmapped.append(video)
        split = "UNMAPPED"
    for label in labels:
        table[split][CLASSES[label]][video] += 1

print(f"=== Dataset: {PATH} ===\n")

split_order = ["TRAIN", "VAL", "TEST", "UNMAPPED"]
grand_total = 0
for split in split_order:
    if split not in table:
        continue
    split_total = 0
    print(f"{'='*50}")
    print(f"{split}")
    print(f"{'='*50}")
    for cls_name in ["Healthy", "Bleached", "Dead"]:
        if cls_name not in table[split]:
            continue
        videos = table[split][cls_name]
        cls_total = sum(videos.values())
        split_total += cls_total
        print(f"\n  {cls_name}: {cls_total} sequences")
        for video, count in sorted(videos.items(), key=lambda x: -x[1]):
            print(f"    {video}: {count}")
    print(f"\n  --- {split} TOTAL: {split_total} sequences ---\n")
    grand_total += split_total

print(f"{'='*50}")
print(f"GRAND TOTAL: {grand_total} sequences")
print(f"{'='*50}")

if unmapped:
    print(f"\nWARNING: videos found in file with no known split mapping (update SPLIT_MAP):")
    for v in unmapped:
        print(f"  {v}")
