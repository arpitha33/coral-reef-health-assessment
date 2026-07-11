"""
Upload frames to coral-health-detection-video:
  - NOAA + Pramukha  → ALL frames
  - CoralVOS 97/98/102 → every 5th frame only

Run:
  python3 upload_every5th.py --dry-run
  python3 upload_every5th.py
"""

import time
import sys
from pathlib import Path
from roboflow import Roboflow

# ── CONFIG ───────────────────────────────────────────────────
API_KEY   = 'yBumcV7KTs03GwWSPNa5'
WORKSPACE = 'arpithas-workspace'
PROJECT   = 'coral-health-detection-video'

FRAMES_BASE   = Path.home() / 'coral_project' / 'VIDEO' / 'frames'
CORALVOS_BASE = Path.home() / 'coral_project' / 'VIDEO' / 'CORALVOS DATASET' / 'partial' / 'images'

# (path, every_nth)
PLAN = [
    # NOAA — all frames
    (FRAMES_BASE / 'noaa1',      1),
    (FRAMES_BASE / 'noaa2',      1),
    (FRAMES_BASE / 'noaa3',      1),
    (FRAMES_BASE / 'noaa4',      1),
    (FRAMES_BASE / 'noaa5',      1),
    (FRAMES_BASE / 'noaa6',      1),
    (FRAMES_BASE / 'noaa7',      1),
    # Pramukha — all frames
    (FRAMES_BASE / 'pramukha1',  1),
    (FRAMES_BASE / 'pramukha2',  1),
    # CoralVOS 97/98/102 — every 5th frame
    (CORALVOS_BASE / 'video97',  5),
    (CORALVOS_BASE / 'video98',  5),
    (CORALVOS_BASE / 'video102', 5),
]

DRY_RUN = '--dry-run' in sys.argv
# ─────────────────────────────────────────────────────────────


def get_jpgs(folder_path, every_nth=1):
    folder = Path(folder_path)
    if not folder.exists():
        return None, None
    files = sorted([
        f for f in folder.iterdir()
        if f.suffix.lower() in ('.jpg', '.jpeg', '.png')
        and 'Zone' not in f.name
    ])
    return files, files[::every_nth]


def main():
    print('=== Upload Frames to Roboflow ===')
    print(f'Project : {WORKSPACE}/{PROJECT}')
    if DRY_RUN:
        print('[DRY RUN]\n')

    print(f'\n{"Folder":<42} {"Strategy":>12} {"Total":>7} {"Upload":>7}')
    print('-' * 70)
    grand_total = grand_upload = 0

    for folder_path, nth in PLAN:
        label     = folder_path.name
        all_files, selected = get_jpgs(folder_path, nth)
        if all_files is None:
            print(f'{label:<42} {"NOT FOUND":>28}')
            continue
        strategy = 'all frames' if nth == 1 else f'every {nth}th'
        print(f'{label:<42} {strategy:>12} {len(all_files):>7} {len(selected):>7}')
        grand_total  += len(all_files)
        grand_upload += len(selected)

    print('-' * 70)
    print(f'{"TOTAL":<42} {"":>12} {grand_total:>7} {grand_upload:>7}')

    if DRY_RUN:
        print('\n[DRY RUN] Done. Remove --dry-run to upload.')
        return

    print(f'\nAbout to upload {grand_upload} frames.')
    confirm = input('Type YES to continue: ').strip()
    if confirm != 'YES':
        print('Aborted.')
        return

    rf      = Roboflow(api_key=API_KEY)
    project = rf.workspace(WORKSPACE).project(PROJECT)

    total_uploaded = total_failed = 0

    for folder_path, nth in PLAN:
        label = folder_path.name
        all_files, selected = get_jpgs(folder_path, nth)
        if all_files is None:
            print(f'\n[SKIP] {label} — not found')
            continue

        print(f'\n{label} ({len(selected)} frames)...')
        uploaded = failed = 0

        for img_path in selected:
            try:
                project.upload(str(img_path))
                uploaded += 1
                total_uploaded += 1
                if uploaded % 25 == 0 or uploaded == len(selected):
                    print(f'  {uploaded}/{len(selected)}')
            except Exception as e:
                failed += 1
                total_failed += 1
                print(f'  [ERROR] {img_path.name}: {e}')
            time.sleep(0.05)

        print(f'  ✓ {label}: {uploaded} uploaded, {failed} failed')

    print(f'\n=== Done === Uploaded: {total_uploaded}  Failed: {total_failed}')


if __name__ == '__main__':
    main()
