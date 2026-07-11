import os

ann = os.path.expanduser("~/coral_project/dataset/v1/ANNOTATIONS/annotations")
for ds in sorted(os.listdir(ann)):
    dp = os.path.join(ann, ds)
    counts = {}
    for sp in ['train', 'valid']:
        p = os.path.join(dp, sp, 'images')
        if os.path.isdir(p): counts[sp] = len(os.listdir(p))
    if not counts: print(f"⚠  {ds[:45]}: no train/valid/images found"); continue
    ratio = counts.get('train', 0) / max(counts.get('valid', 1), 1)
    flag = "⚠️ PRE-AUGMENTED — SKIP in Step 21" if ratio > 6 else "✅ Normal"
    print(f"{flag}")
    print(f"  {ds[:45]}  train:{counts.get('train',0)}  valid:{counts.get('valid',0)}  ratio:{ratio:.1f}x\n")
