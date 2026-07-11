import os
from roboflow import Roboflow

rf = Roboflow(api_key="yBumcV7KTs03GwWSPNa5")
project = rf.workspace("arpithas-workspace").project("coral-health-detection-video")

extra_videos = ['video97', 'video98', 'video102']
extra_base = os.path.expanduser("~/coral_project/VIDEO/CORALVOS DATASET/partial/images")

for vid in extra_videos:
    vid_path = os.path.join(extra_base, vid)
    if not os.path.isdir(vid_path): continue
    frames = [f for f in sorted(os.listdir(vid_path))
              if f.endswith('.jpg') and 'Zone' not in f]
    print(f"Uploading {vid} — {len(frames)} frames (ALL)...")
    for img_name in frames:
        img_path = os.path.join(vid_path, img_name)
        try:
            project.upload(img_path)
        except Exception as e:
            print(f"  ⚠ Failed: {img_name} — {e}")
    print(f"✓ {vid} done")

print("✅ Extra CoralVOS frames uploaded")
