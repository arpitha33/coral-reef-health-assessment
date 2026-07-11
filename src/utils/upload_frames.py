import os
from roboflow import Roboflow

rf = Roboflow(api_key="yBumcV7KTs03GwWSPNa5")
project = rf.workspace("arpithas-workspace").project("coral-health-detection-video")

frames_dir = os.path.expanduser("~/coral_project/VIDEO/frames")

for folder in sorted(os.listdir(frames_dir)):
    folder_path = os.path.join(frames_dir, folder)
    if not os.path.isdir(folder_path): continue
    if 'labels' in folder: continue

    # handle coralvos subfolders
    imgs = []
    if folder == 'coralvos':
        for sub in sorted(os.listdir(folder_path)):
            sub_path = os.path.join(folder_path, sub)
            if os.path.isdir(sub_path) and 'labels' not in sub:
                for img in sorted(os.listdir(sub_path)):
                    if img.endswith('.jpg'):
                        imgs.append((sub_path, sub, img))
    else:
        for img in sorted(os.listdir(folder_path)):
            if img.endswith('.jpg'):
                imgs.append((folder_path, folder, img))

    print(f"Uploading {folder} — {len(imgs)} images...")
    for img_dir, vid_name, img_name in imgs:
        img_path = os.path.join(img_dir, img_name)
        label_path = os.path.join(
            frames_dir, 'coralvos', vid_name + '_labels',
            img_name.replace('.jpg', '.txt')
        ) if folder == 'coralvos' else None

        try:
            if label_path and os.path.exists(label_path):
                project.upload(img_path, annotation_path=label_path)
            else:
                project.upload(img_path)
        except Exception as e:
            print(f"  ⚠ Failed: {img_name} — {e}")

    print(f"✓ {folder} done")

print("✅ All frames uploaded")
