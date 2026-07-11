"""
remove_contaminated_track.py
Excludes coral_1 from coralvos_video35 (TEST) -- documented, visually
confirmed Healthy->Dead->Healthy transition means every whole-track window
from this coral inherits a mislabeled middle segment. Content-based
exclusion, same standard as video8. Everything else untouched -- keeps
video13/17/50 since removing them last run made results WORSE, not better.
"""
import json

IN_PATH  = "lstm_dataset_corrected_final_v2.json"
OUT_PATH = "lstm_dataset_corrected_final_v3.json"

data = json.load(open(IN_PATH))
X, y, meta = data["X"], data["y"], data["meta"]

keep = [i for i, m in enumerate(meta)
        if not (m["video"] == "coralvos_video35" and m["coral"] == "coral_1")]

removed = len(meta) - len(keep)
print(f"Removing {removed} sequences (coralvos_video35 / coral_1)")

data["X"] = [X[i] for i in keep]
data["y"] = [y[i] for i in keep]
data["meta"] = [meta[i] for i in keep]
data["n_samples"] = len(data["X"])

json.dump(data, open(OUT_PATH, "w"), indent=2)
print(f"Saved -> {OUT_PATH}, total sequences: {data['n_samples']}") 

