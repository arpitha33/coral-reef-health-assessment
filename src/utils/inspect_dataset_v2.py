import json

PATH = "/home/arpitha/coral_project/tracking/lstm_dataset_expanded.json"

with open(PATH) as f:
    data = json.load(f)

print(f"Top-level type: {type(data)}")

if isinstance(data, dict):
    print(f"Top-level keys ({len(data)}):")
    for k, v in data.items():
        if isinstance(v, list):
            print(f"  '{k}': list, length={len(v)}, first item type={type(v[0]) if v else 'empty'}")
        elif isinstance(v, dict):
            print(f"  '{k}': dict, keys={list(v.keys())[:10]}")
        else:
            print(f"  '{k}': {type(v)} -> {str(v)[:100]}")
else:
    print(f"Top-level list, length={len(data)}")

print()
print("=== Full dump of any key that looks like metadata/labels (not raw numeric sequences) ===")
if isinstance(data, dict):
    for k, v in data.items():
        is_numeric_seq = (
            isinstance(v, list) and len(v) > 0 and
            isinstance(v[0], list) and len(v[0]) > 0 and
            isinstance(v[0][0], (int, float))
        )
        if not is_numeric_seq:
            print(f"--- '{k}' ---")
            print(json.dumps(v, indent=2)[:2000])
            print()
