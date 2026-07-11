import cv2, os

CORAL = os.path.expanduser("~/coral_project/VIDEO/CORALVOS DATASET/partial")
masks_b  = f"{CORAL}/masks"
images_b = f"{CORAL}/images"
out_dir  = os.path.expanduser("~/coral_project/VIDEO/frames/coralvos")

conv, skip = 0, []

for vid in sorted(os.listdir(masks_b)):
    oi = os.path.join(out_dir, f"coralvos_{vid}")
    ol = os.path.join(out_dir, f"coralvos_{vid}_labels")
    os.makedirs(oi, exist_ok=True)
    os.makedirs(ol, exist_ok=True)

    mask_vid_path = os.path.join(masks_b, vid)
    img_vid_path  = os.path.join(images_b, vid)

    for mname in sorted(os.listdir(mask_vid_path)):
        if mname.endswith('Zone.Identifier'): continue
        try:
            mask = cv2.imread(os.path.join(mask_vid_path, mname), cv2.IMREAD_GRAYSCALE)
            if mask is None: raise ValueError()
            H, W = mask.shape
            cs, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            boxes = []
            for c in cs:
                if cv2.contourArea(c) < 100: continue
                x, y, w, h = cv2.boundingRect(c)
                boxes.append(f"0 {(x+w/2)/W:.6f} {(y+h/2)/H:.6f} {w/W:.6f} {h/H:.6f}")
            stem  = os.path.splitext(mname)[0]
            fname = f"coralvos_{vid}_{stem}"
            # Fix: look for .jpg instead of .png
            isrc  = os.path.join(img_vid_path, stem + '.jpg')
            if os.path.exists(isrc):
                img = cv2.imread(isrc)
                if img is not None:
                    cv2.imwrite(os.path.join(oi, fname+'.jpg'),
                        cv2.resize(img, (640,640)))
            with open(os.path.join(ol, fname+'.txt'), 'w') as f:
                f.write('\n'.join(boxes))
            conv += 1
        except Exception as e:
            skip.append(mname)

print(f"✓ Converted: {conv}  Skipped: {len(skip)}")
print("⚠ All class IDs = 0 (placeholder) → fix in Step 16")
