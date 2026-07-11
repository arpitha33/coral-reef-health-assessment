import json

PATH = "/home/arpitha/coral_project/tracking/lstm_dataset_expanded.json"

with open(PATH) as f:
    data = json.load(f)

entries = data if isinstance(data, list) else list(data.values())
print(f"Total sequences in file: {len(entries)}")
print()

sample = entries[0]
print("=== Structure of one entry (so we know the real field names) ===")
if isinstance(sample, dict):
    for k, v in sample.items():
        preview = str(v)
        if len(preview) > 120:
            preview = preview[:120] + " ...(truncated)"
        print(f"  {k}: {preview}")
else:
    print(f"  entry type: {type(sample)} -> {str(sample)[:200]}")

print()
print("=== Searching all entries for any field containing 'video107', 'video88', 'video8', 'video35' ===")
for tag in ["video107", "video88", "video8", "video35"]:
    hits = [e for e in entries if tag in json.dumps(e)]
    print(f"  '{tag}': {len(hits)} matching entries")
