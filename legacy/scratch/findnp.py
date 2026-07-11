import os

ann = os.path.expanduser("~/coral_project/dataset/v1/ANNOTATIONS/annotations")
if not os.path.exists(ann):
    ann = os.path.expanduser("~/coral_project/dataset/v1/annotations")

print("Folders found:")
for ds in sorted(os.listdir(ann)):
    dp = os.path.join(ann, ds)
    if not os.path.isdir(dp): continue
    tr = os.path.join(dp, 'train', 'images')
    vl = os.path.join(dp, 'valid', 'images')
    tr_count = len(os.listdir(tr)) if os.path.exists(tr) else 0
    vl_count = len(os.listdir(vl)) if os.path.exists(vl) else 0
    print(f"  {ds[:55]:<55} train={tr_count}  val={vl_count}")

