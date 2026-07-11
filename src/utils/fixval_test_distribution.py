# ~/coral_project/fix_val_test_distribution.py
import os, shutil, random

TRAIN_IMG = os.path.expanduser("~/coral_project/dataset/v1/final/train/images")
TRAIN_LBL = os.path.expanduser("~/coral_project/dataset/v1/final/train/labels")
VAL_IMG   = os.path.expanduser("~/coral_project/dataset/v1/final/val/images")
VAL_LBL   = os.path.expanduser("~/coral_project/dataset/v1/final/val/labels")
TEST_IMG  = os.path.expanduser("~/coral_project/dataset/v1/final/test/images")
TEST_LBL  = os.path.expanduser("~/coral_project/dataset/v1/final/test/labels")

random.seed(42)

def is_original(fname):
    return "_aug" not in fname and "_bleach" not in fname

def get_originals_with_class(cls_id):
    """Get original label files containing cls_id"""
    results = []
    for f in os.listdir(TRAIN_LBL):
        if not f.endswith('.txt'): continue
        if not is_original(f): continue
        fpath = os.path.join(TRAIN_LBL, f)
        with open(fpath) as fp:
            if any(line.startswith(f'{cls_id} ') for line in fp):
                img_name = f.replace('.txt', '.jpg')
                if os.path.exists(os.path.join(TRAIN_IMG, img_name)):
                    results.append(f)
    return results

def move_files(label_files, dest_img, dest_lbl):
    moved = 0
    for lf in label_files:
        img_name = lf.replace('.txt', '.jpg')
        src_img = os.path.join(TRAIN_IMG, img_name)
        src_lbl = os.path.join(TRAIN_LBL, lf)
        if os.path.exists(src_img) and os.path.exists(src_lbl):
            shutil.move(src_img, os.path.join(dest_img, img_name))
            shutil.move(src_lbl, os.path.join(dest_lbl, lf))
            moved += 1
    return moved

# --- Bleached (class 1) ---
bleached = get_originals_with_class(1)
random.shuffle(bleached)
print(f"Original Bleached images in train: {len(bleached)}")

to_val  = bleached[:200]
to_test = bleached[200:350]

moved = move_files(to_val, VAL_IMG, VAL_LBL)
print(f"Moved {moved} Bleached → val")
moved = move_files(to_test, TEST_IMG, TEST_LBL)
print(f"Moved {moved} Bleached → test")

# --- Dead (class 2) ---
dead = get_originals_with_class(2)
random.shuffle(dead)
print(f"Original Dead images in train: {len(dead)}")

to_val  = dead[:200]
to_test = dead[200:350]

moved = move_files(to_val, VAL_IMG, VAL_LBL)
print(f"Moved {moved} Dead → val")
moved = move_files(to_test, TEST_IMG, TEST_LBL)
print(f"Moved {moved} Dead → test")

print("\nDone. Recount now:")
print("Run: grep -rh '^0 ' ~/coral_project/dataset/v1/final/val/labels/*.txt | wc -l")
print("     grep -rh '^1 ' ~/coral_project/dataset/v1/final/val/labels/*.txt | wc -l")
print("     grep -rh '^2 ' ~/coral_project/dataset/v1/final/val/labels/*.txt | wc -l")
