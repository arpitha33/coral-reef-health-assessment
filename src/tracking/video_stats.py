import json
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
PATH = REPO_ROOT / "data" / "sequences" / "lstm_dataset_expanded.json"

with open(PATH) as f:
    data = json.load(f)

meta = data["meta"]
y = data["y"]
classes = data["classes"]

# group by video
by_video = defaultdict(list)
for i, m in enumerate(meta):
    by_video[m["video"]].append({"coral": m["coral"], "n_frames": m["n_frames"], "label": classes[str(y[i])]})

for target in ["coralvos_video8", "coralvos_video107", "coralvos_video88", "coralvos_video35"]:
    entries = by_video.get(target, [])
    print(f"=== {target} ===")
    print(f"  Total sequences (coral tracks): {len(entries)}")
    if entries:
        unique_corals = set(e["coral"] for e in entries)
        print(f"  Unique coral track IDs: {len(unique_corals)}")
        frame_lens = [e["n_frames"] for e in entries]
        print(f"  n_frames range: min={min(frame_lens)}, max={max(frame_lens)}, avg={sum(frame_lens)/len(frame_lens):.1f}")
        labels = [e["label"] for e in entries]
        label_counts = {l: labels.count(l) for l in set(labels)}
        print(f"  Label distribution: {label_counts}")
    else:
        print("  Not found in dataset")
    print()

print("=== All unique video names in dataset (for reference) ===")
print(sorted(by_video.keys()))
