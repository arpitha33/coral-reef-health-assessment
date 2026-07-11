"""
Step 2: CLAHE Experiment
Covers:
  Experiment 1 — mAP50: w/o CLAHE vs w/ CLAHE per distortion
  Experiment 4 — per-class F1 (Healthy/Bleached/Dead) per distortion

Run: python clahe_experiment.py
Outputs:
  ~/coral_project/clahe_experiment/clahe_results.json    ← Exp 1 table
  ~/coral_project/clahe_experiment/perclass_results.json ← Exp 4 table
"""

import cv2, os, shutil, json, numpy as np
from collections import defaultdict
from ultralytics import YOLO

# ── PATHS ─────────────────────────────────────────────────────────────────────
MODEL_PATH  = os.path.expanduser("~/coral_project/model/best.pt")
TEST_IMAGES = os.path.expanduser("~/coral_project/dataset/v1/final/test/images")
TEST_LABELS = os.path.expanduser("~/coral_project/dataset/v1/final/test/labels")
OUT_DIR     = os.path.expanduser("~/coral_project/clahe_experiment")
DIST_DIR    = os.path.join(OUT_DIR, "distorted_sets")
os.makedirs(DIST_DIR, exist_ok=True)

CLASSES     = {0: "Healthy", 1: "Bleached", 2: "Dead"}
IOU_THRESH  = 0.5
CONF_THRESH = 0.25

# ── DISTORTIONS ───────────────────────────────────────────────────────────────
def apply_blur(img):
    return cv2.GaussianBlur(img, (15, 15), 0)

def apply_low_light(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 2] *= 0.3
    return cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR)

def apply_noise(img):
    noise = np.random.normal(0, 25, img.shape).astype(np.int16)
    return np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

def apply_clahe(img):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l = clahe.apply(l)
    return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)

DISTORTIONS = {
    "original":  lambda img: img,
    "blur":      apply_blur,
    "low_light": apply_low_light,
    "noise":     apply_noise,
}

# ── BUILD DISTORTED SET ───────────────────────────────────────────────────────
def build_distorted_set(dist_name, dist_fn, use_clahe):
    tag     = "clahe" if use_clahe else "plain"
    out_img = os.path.join(DIST_DIR, f"{dist_name}_{tag}", "images")
    out_lbl = os.path.join(DIST_DIR, f"{dist_name}_{tag}", "labels")
    os.makedirs(out_img, exist_ok=True)
    os.makedirs(out_lbl, exist_ok=True)

    img_files = [f for f in os.listdir(TEST_IMAGES)
                 if f.lower().endswith(('.jpg', '.png'))]
    for fname in img_files:
        img = cv2.imread(os.path.join(TEST_IMAGES, fname))
        if img is None:
            continue
        img = dist_fn(img)
        if use_clahe:
            img = apply_clahe(img)
        cv2.imwrite(os.path.join(out_img, fname), img)
        lbl = fname.rsplit('.', 1)[0] + '.txt'
        src = os.path.join(TEST_LABELS, lbl)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(out_lbl, lbl))

    print(f"    Built {dist_name}_{tag} ({len(img_files)} images)")
    return out_img, out_lbl

# ── LOAD GT ───────────────────────────────────────────────────────────────────
def load_gt(lbl_dir, img_dir):
    gt = {}
    for fname in os.listdir(img_dir):
        if not fname.lower().endswith(('.jpg', '.png')):
            continue
        lbl_file = os.path.join(lbl_dir, fname.rsplit('.', 1)[0] + '.txt')
        boxes = []
        if os.path.exists(lbl_file):
            with open(lbl_file) as f:
                for line in f:
                    p = line.strip().split()
                    if len(p) == 5:
                        boxes.append({
                            "class_id": int(float(p[0])),
                            "cx": float(p[1]), "cy": float(p[2]),
                            "w":  float(p[3]), "h":  float(p[4]),
                        })
        gt[fname] = boxes
    return gt

# ── IoU HELPERS ───────────────────────────────────────────────────────────────
def yolo_to_xyxy(cx, cy, w, h, iw, ih):
    return ((cx - w/2)*iw, (cy - h/2)*ih,
            (cx + w/2)*iw, (cy + h/2)*ih)

def iou(b1, b2):
    ix1 = max(b1[0], b2[0]); iy1 = max(b1[1], b2[1])
    ix2 = min(b1[2], b2[2]); iy2 = min(b1[3], b2[3])
    inter = max(0, ix2-ix1) * max(0, iy2-iy1)
    union = ((b1[2]-b1[0])*(b1[3]-b1[1]) +
             (b2[2]-b2[0])*(b2[3]-b2[1]) - inter)
    return inter / union if union > 0 else 0.0

# ── COMPUTE METRICS ───────────────────────────────────────────────────────────
def compute_metrics(model, img_dir, lbl_dir):
    """Returns mAP50 and per-class precision/recall/F1."""
    gt_all    = load_gt(lbl_dir, img_dir)
    img_files = [f for f in os.listdir(img_dir) if f.lower().endswith(('.jpg', '.png'))]

    tp = defaultdict(int)
    fp = defaultdict(int)
    fn = defaultdict(int)
    all_scores = defaultdict(list)   # cls_id → [(conf, is_tp)]
    gt_count   = defaultdict(int)

    for fname in img_files:
        img_path = os.path.join(img_dir, fname)
        img = cv2.imread(img_path)
        if img is None:
            continue
        ih, iw = img.shape[:2]

        gt_boxes = gt_all.get(fname, [])
        for b in gt_boxes:
            gt_count[b["class_id"]] += 1

        results = model.predict(
            source=img_path, imgsz=640,
            conf=CONF_THRESH, iou=0.45, verbose=False,
        )
        if not results or results[0].boxes is None:
            for b in gt_boxes:
                fn[b["class_id"]] += 1
            continue

        boxes     = results[0].boxes
        pred_cls  = boxes.cls.cpu().numpy().astype(int)
        pred_conf = boxes.conf.cpu().numpy()
        pred_xyxy = boxes.xyxy.cpu().numpy()

        gt_xyxy   = [yolo_to_xyxy(b["cx"], b["cy"], b["w"], b["h"], iw, ih)
                     for b in gt_boxes]
        gt_cls    = [b["class_id"] for b in gt_boxes]
        gt_matched = [False] * len(gt_boxes)

        for pi in np.argsort(-pred_conf):
            p_cls  = pred_cls[pi]
            p_conf = pred_conf[pi]
            p_box  = pred_xyxy[pi]
            best_iou, best_gi = 0, -1
            for gi, g_box in enumerate(gt_xyxy):
                if gt_matched[gi] or gt_cls[gi] != p_cls:
                    continue
                v = iou(p_box, g_box)
                if v > best_iou:
                    best_iou, best_gi = v, gi
            if best_iou >= IOU_THRESH and best_gi >= 0:
                tp[p_cls] += 1
                gt_matched[best_gi] = True
                all_scores[p_cls].append((p_conf, 1))
            else:
                fp[p_cls] += 1
                all_scores[p_cls].append((p_conf, 0))

        for gi, matched in enumerate(gt_matched):
            if not matched:
                fn[gt_cls[gi]] += 1

    # Per-class F1
    per_class = {}
    for cls_id, cls_name in CLASSES.items():
        t = tp[cls_id]; f = fp[cls_id]; n = fn[cls_id]
        prec = t / (t + f) if (t + f) > 0 else 0.0
        rec  = t / (t + n) if (t + n) > 0 else 0.0
        f1   = 2*prec*rec / (prec+rec) if (prec+rec) > 0 else 0.0
        per_class[cls_name] = {
            "precision": round(prec, 4),
            "recall":    round(rec,  4),
            "f1":        round(f1,   4),
        }

    # mAP50 via 11-point interpolation
    ap_list = []
    for cls_id in CLASSES:
        scores   = sorted(all_scores[cls_id], key=lambda x: -x[0])
        total_gt = gt_count[cls_id]
        if total_gt == 0:
            continue
        tp_c = fp_c = 0
        precs, recs = [], []
        for _, is_tp in scores:
            tp_c += is_tp; fp_c += (1 - is_tp)
            precs.append(tp_c / (tp_c + fp_c))
            recs.append(tp_c / total_gt)
        ap = sum(max((p for p, r in zip(precs, recs) if r >= t), default=0)
                 for t in np.linspace(0, 1, 11)) / 11
        ap_list.append(ap)

    map50 = round(float(np.mean(ap_list)) if ap_list else 0.0, 4)
    return map50, per_class

# ── MAIN ──────────────────────────────────────────────────────────────────────
def main():
    print("\n=== CLAHE Experiment (Exp 1 + Exp 4) ===\n")
    model = YOLO(MODEL_PATH)

    exp1 = {}   # dist → {plain: map50, clahe: map50}
    exp4 = {}   # dist → {plain/clahe → {class: f1}}

    for dist_name, dist_fn in DISTORTIONS.items():
        print(f"\n[{dist_name}]")
        exp1[dist_name] = {}
        exp4[dist_name] = {}

        for use_clahe in [False, True]:
            tag = "w/ CLAHE" if use_clahe else "w/o CLAHE"
            img_dir, lbl_dir = build_distorted_set(dist_name, dist_fn, use_clahe)

            print(f"  Evaluating {tag}...")
            map50, per_class = compute_metrics(model, img_dir, lbl_dir)

            exp1[dist_name][tag] = map50
            exp4[dist_name][tag] = {cls: v["f1"] for cls, v in per_class.items()}

            print(f"    mAP50 = {map50}")
            for cls, v in per_class.items():
                print(f"    {cls:<10} P={v['precision']:.4f}  R={v['recall']:.4f}  F1={v['f1']:.4f}")

    # ── PRINT EXPERIMENT 1 TABLE ──────────────────────────────────────────────
    print("\n\n══════════════════════════════════════════════════════")
    print("EXPERIMENT 1 — mAP50 w/o CLAHE vs w/ CLAHE")
    print("══════════════════════════════════════════════════════")
    print(f"{'Distortion':<14} {'w/o CLAHE':>10} {'w/ CLAHE':>10} {'Δ mAP50':>10}")
    print("-" * 48)
    for dist, vals in exp1.items():
        plain = vals.get("w/o CLAHE", 0)
        clahe = vals.get("w/ CLAHE",  0)
        delta = round(clahe - plain, 4)
        sign  = "+" if delta >= 0 else ""
        print(f"{dist:<14} {plain:>10.4f} {clahe:>10.4f} {sign}{delta:>9.4f}")

    # ── PRINT EXPERIMENT 4 TABLE ──────────────────────────────────────────────
    print("\n\n══════════════════════════════════════════════════════")
    print("EXPERIMENT 4 — Per-Class F1 under Distortions")
    print("══════════════════════════════════════════════════════")
    print(f"{'Distortion':<14} {'Condition':<12} {'Healthy':>10} {'Bleached':>10} {'Dead':>10}")
    print("-" * 60)
    for dist in exp4:
        for tag in ["w/o CLAHE", "w/ CLAHE"]:
            h  = exp4[dist].get(tag, {}).get("Healthy",  0.0)
            bl = exp4[dist].get(tag, {}).get("Bleached", 0.0)
            d  = exp4[dist].get(tag, {}).get("Dead",     0.0)
            print(f"{dist:<14} {tag:<12} {h:>10.4f} {bl:>10.4f} {d:>10.4f}")
        print()

    # ── SAVE ─────────────────────────────────────────────────────────────────
    out1 = os.path.join(OUT_DIR, "clahe_results.json")
    out4 = os.path.join(OUT_DIR, "perclass_results.json")
    with open(out1, "w") as f:
        json.dump(exp1, f, indent=2)
    with open(out4, "w") as f:
        json.dump(exp4, f, indent=2)

    print(f"✓ Exp 1 saved → {out1}")
    print(f"✓ Exp 4 saved → {out4}")

if __name__ == "__main__":
    main()
