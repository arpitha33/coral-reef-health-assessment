"""
inspect_video35_tracks.py
Re-runs tracking on video35, then extracts the actual frame images for
specific coral tracks (coral_1, coral_9 by default) into labeled folders
so you can visually check what's really in frame during the Dead-classified
stretches.
"""

import os, shutil
from ultralytics import YOLO

MODEL_PATH = os.path.expanduser("~/coral_project/model/best.pt")
FRAME_DIR  = os.path.expanduser("~/coral_project/VIDEO/frames/coralvos/video35")
OUT_DIR    = os.path.expanduser("~/coral_project/video35_track_check")

CONF_THRESH = 0.25
CLASSES = {0: "H", 1: "B", 2: "D"}
TRACKS_TO_CHECK = ["coral_1", "coral_9"]  # from your last output

def main():
    model = YOLO(MODEL_PATH)
    frame_files = sorted([f for f in os.listdir(FRAME_DIR)
                          if f.lower().endswith(('.jpg', '.png'))])

    coral_frames = {t: [] for t in TRACKS_TO_CHECK}

    print(f"Tracking {len(frame_files)} frames...")
    for frame_idx, fname in enumerate(frame_files):
        img_path = os.path.join(FRAME_DIR, fname)
        results = model.track(
            source=img_path, imgsz=640,
            conf=CONF_THRESH, iou=0.45,
            tracker="bytetrack.yaml",
            persist=True, verbose=False,
        )
        if not results or results[0].boxes is None or results[0].boxes.id is None:
            continue

        boxes = results[0].boxes
        track_ids = boxes.id.cpu().numpy().astype(int)
        confs     = boxes.conf.cpu().numpy()
        yolo_cls  = boxes.cls.cpu().numpy().astype(int)

        for tid, conf, y_cls in zip(track_ids, confs, yolo_cls):
            coral_id = f"coral_{tid}"
            if coral_id in TRACKS_TO_CHECK:
                coral_frames[coral_id].append({
                    "frame_idx": frame_idx, "filename": fname,
                    "class": CLASSES[int(y_cls)], "conf": round(float(conf), 4)
                })

    if os.path.exists(OUT_DIR):
        shutil.rmtree(OUT_DIR)
    os.makedirs(OUT_DIR)

    for coral_id, frames in coral_frames.items():
        track_dir = os.path.join(OUT_DIR, coral_id)
        os.makedirs(track_dir, exist_ok=True)
        print(f"\n{coral_id}: {len(frames)} frames tracked")
        for pos, fr in enumerate(frames):
            src = os.path.join(FRAME_DIR, fr["filename"])
            # name preserves order + predicted class + original filename for easy eyeballing
            dst = os.path.join(track_dir, f"{pos:03d}_{fr['class']}_{fr['filename']}")
            shutil.copy(src, dst)
            print(f"  [{pos:03d}] {fr['filename']} -> {fr['class']} (conf={fr['conf']})")

    print(f"\nDone. Open folders in: {OUT_DIR}")
    print("Files are named 000_H_..., 001_H_..., etc — sorted by position in track,")
    print("so you can flip through in order and see exactly where/why it shifts to D.")

if __name__ == "__main__":
    main()
