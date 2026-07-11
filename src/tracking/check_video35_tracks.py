import json
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
PATH = REPO_ROOT / "legacy" / "datasets" / "lstm_dataset_corrected.json"
CLASSES = {0: "H", 1: "B", 2: "D"}

with open(PATH) as f:
    data = json.load(f)

X, y, meta = data["X"], data["y"], data["meta"]

print("=== Per-sequence breakdown for coralvos_video35 ===\n")
for i, m in enumerate(meta):
    if m["video"] != "coralvos_video35":
        continue

    seq = X[i]
    # decode each frame's detected class from one-hot; skip zero-padding rows
    frame_classes = []
    for frame in seq:
        onehot = frame[:3]
        if sum(onehot) == 0:
            continue  # padding
        cls_id = onehot.index(1.0)
        frame_classes.append(CLASSES[cls_id])

    counts = Counter(frame_classes)
    pattern = "".join(frame_classes)
    print(f"coral_id={m['coral']}  n_frames={m['n_frames']}  real_frames_in_window={len(frame_classes)}")
    print(f"  counts: {dict(counts)}")
    print(f"  pattern: {pattern}")
    print()
