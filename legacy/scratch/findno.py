import os

base = os.path.expanduser("~/coral_project/dataset/v1/final")

for split in ["train", "val", "test"]:
    img_dir = os.path.join(base, split, "images")
    lbl_dir = os.path.join(base, split, "labels")
    if not os.path.exists(img_dir):
        print(f"{split}: not found"); continue
    
    imgs = [f for f in os.listdir(img_dir) if f.lower().endswith(('.jpg','.png'))]
    class_counts = {0:0, 1:0, 2:0}
    
    if os.path.exists(lbl_dir):
        for lf in os.listdir(lbl_dir):
            if not lf.endswith('.txt'): continue
            with open(os.path.join(lbl_dir, lf)) as f:
                for line in f:
                    line = line.strip()
                    if not line: continue
                    parts = line.split()
                    if len(parts) == 0: continue
                    try:
                        cls = int(float(parts[0]))
                        if cls in class_counts:
                            class_counts[cls] += 1
                    except: continue
    
    print(f"\n{split.upper()}: {len(imgs)} images")
    print(f"  Healthy  (0): {class_counts[0]}")
    print(f"  Bleached (1): {class_counts[1]}")
    print(f"  Dead     (2): {class_counts[2]}")
