import os, json, warnings
import numpy as np
import cv2
from tqdm import tqdm
from skimage.feature import hog, local_binary_pattern
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from joblib import dump
warnings.filterwarnings('ignore')

# ─── CONFIG ───────────────────────────────────────────────────────────────────
BASE    = os.path.expanduser("~/coral_project/dataset/v1/final")
OUT_DIR = os.path.expanduser("~/coral_project/baseline_results")
CLASSES = {0: "Healthy", 1: "Bleached", 2: "Dead"}
IMG_SIZE = 64   # resize cropped bbox to 64x64
LBP_R, LBP_P = 1, 8
os.makedirs(OUT_DIR, exist_ok=True)

# ─── FEATURE EXTRACTION ───────────────────────────────────────────────────────
def extract_features(img_bgr):
    img = cv2.resize(img_bgr, (IMG_SIZE, IMG_SIZE))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # 1. HOG
    hog_feat = hog(gray, orientations=9, pixels_per_cell=(8,8),
                   cells_per_block=(2,2), visualize=False)

    # 2. Color histogram (HSV — better for underwater colour shifts)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    hist_h = cv2.calcHist([hsv],[0],None,[32],[0,180]).flatten()
    hist_s = cv2.calcHist([hsv],[1],None,[32],[0,256]).flatten()
    hist_v = cv2.calcHist([hsv],[2],None,[32],[0,256]).flatten()
    color_feat = np.concatenate([hist_h, hist_s, hist_v])
    color_feat = color_feat / (color_feat.sum() + 1e-6)  # normalize

    # 3. LBP
    lbp = local_binary_pattern(gray, LBP_P, LBP_R, method='uniform')
    lbp_hist, _ = np.histogram(lbp, bins=LBP_P+2, range=(0, LBP_P+2), density=True)

    return np.concatenate([hog_feat, color_feat, lbp_hist])

def load_split(split_name):
    img_dir = os.path.join(BASE, split_name, "images")
    lbl_dir = os.path.join(BASE, split_name, "labels")
    X, y, skipped = [], [], 0

    files = [f for f in os.listdir(img_dir) if f.lower().endswith(('.jpg','.jpeg','.png'))]
    for fname in tqdm(files, desc=f"  {split_name}", ncols=70):
        stem = os.path.splitext(fname)[0]
        lbl_path = os.path.join(lbl_dir, stem + ".txt")
        img_path = os.path.join(img_dir, fname)

        if not os.path.exists(lbl_path):
            skipped += 1; continue

        img = cv2.imread(img_path)
        if img is None:
            skipped += 1; continue
        H, W = img.shape[:2]

        with open(lbl_path) as f:
            lines = [l.strip() for l in f if l.strip()]

        if not lines:
            skipped += 1; continue

        for line in lines:
            parts = line.split()
            if len(parts) != 5: continue
            cls_id = int(float(parts[0]))
            cx, cy, bw, bh = map(float, parts[1:])
            x1 = max(0, int((cx - bw/2) * W))
            y1 = max(0, int((cy - bh/2) * H))
            x2 = min(W, int((cx + bw/2) * W))
            y2 = min(H, int((cy + bh/2) * H))
            if x2 - x1 < 8 or y2 - y1 < 8: continue  # skip tiny boxes
            crop = img[y1:y2, x1:x2]
            try:
                feat = extract_features(crop)
                X.append(feat); y.append(cls_id)
            except Exception:
                skipped += 1

    print(f"    → {len(X)} samples, {skipped} skipped")
    return np.array(X), np.array(y)

# ─── LOAD DATA ────────────────────────────────────────────────────────────────
print("\n[1/4] Extracting features from bounding box crops...")
X_train, y_train = load_split("train")
X_val,   y_val   = load_split("val")
X_test,  y_test  = load_split("test")

# ─── SCALE ────────────────────────────────────────────────────────────────────
print("\n[2/4] Scaling features...")
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_val_s   = scaler.transform(X_val)
X_test_s  = scaler.transform(X_test)
dump(scaler, os.path.join(OUT_DIR, "scaler.joblib"))

# ─── TRAIN & EVALUATE ─────────────────────────────────────────────────────────
results = {}

for name, model in [
    ("SVM",           SVC(kernel='rbf', C=10, gamma='scale', class_weight='balanced', random_state=42)),
    ("RandomForest",  RandomForestClassifier(n_estimators=200, class_weight='balanced', n_jobs=-1, random_state=42)),
]:
    print(f"\n[3/4] Training {name}...")
    model.fit(X_train_s, y_train)
    dump(model, os.path.join(OUT_DIR, f"{name.lower()}_model.joblib"))

    print(f"  Evaluating {name}...")
    for split_name, Xs, ys in [("val", X_val_s, y_val), ("test", X_test_s, y_test)]:
        preds = model.predict(Xs)
        acc   = accuracy_score(ys, preds)
        report = classification_report(ys, preds,
                     target_names=["Healthy","Bleached","Dead"], output_dict=True)
        cm = confusion_matrix(ys, preds).tolist()
        results[f"{name}_{split_name}"] = {"accuracy": acc, "report": report, "cm": cm}
        print(f"\n  ── {name} on {split_name} ──")
        print(f"  Accuracy: {acc:.4f}")
        print(classification_report(ys, preds, target_names=["Healthy","Bleached","Dead"]))

# ─── SAVE RESULTS ─────────────────────────────────────────────────────────────
print("\n[4/4] Saving results...")
with open(os.path.join(OUT_DIR, "baseline_results.json"), "w") as f:
    json.dump(results, f, indent=2)

print(f"\n✅ Done. Results → {OUT_DIR}/baseline_results.json")
print(f"   Models saved: svm_model.joblib, randomforest_model.joblib")

# ─── SUMMARY TABLE ────────────────────────────────────────────────────────────
print("\n┌─────────────────────────────────────────────────────────┐")
print("│                  BASELINE RESULTS SUMMARY              │")
print("├────────────────┬───────────┬──────────┬────────────────┤")
print("│ Model          │ Split     │ Accuracy │ Bleached F1    │")
print("├────────────────┼───────────┼──────────┼────────────────┤")
for key, v in results.items():
    model_n, split_n = key.rsplit("_", 1)
    acc = v["accuracy"]
    bl_f1 = v["report"]["Bleached"]["f1-score"]
    print(f"│ {model_n:<14} │ {split_n:<9} │   {acc:.3f}  │     {bl_f1:.3f}      │")
print("└────────────────┴───────────┴──────────┴────────────────┘")
