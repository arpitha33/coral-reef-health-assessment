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

FRAMES_BASE = Path.home() / 'coral_project' / 'VIDEO' / 'frames'

# ALL frames
FOLDERS_ALL = [
    'noaa1', 'noaa2', 'noaa3', 'noaa4', 'noaa5', 'noaa6', 'noaa7',
    'pramukha1', 'pramukha2',
]

# Every 5th frame only
FOLDERS_EVERY5 = [
    'coralvos/coralvos_video97',
    'coralvos/coralvos_video98',
    'coralvos/coralvos_video102',
]

DRY_RUN = '--dry-run' in sys.argv
# ─────────────────────────────────────────────────────────────


def get_jpgs(folder_path, every_nth=1):
    folder = Path(folder_path)
    if not folder.exists():
        return None
    files = sorted([
        f for f in folder.iterdir()
        if f.suffix.lower() == '.jpg' and 'Zone' not in f.name
    ])
    return files[::every_nth]


def main():
    print('=== Upload Frames to Roboflow ===')
    print(f'Project : {WORKSPACE}/{PROJECT}')
    if DRY_RUN:
        print('[DRY RUN]\n')

    # Build full plan
    plan = [(f, 1) for f in FOLDERS_ALL] + [(f, 5) for f in FOLDERS_EVERY5]

    # Preview table
    print(f'\n{"Folder":<42} {"Strategy":>12} {"Total":>7} {"Upload":>7}')
    print('-' * 70)
    grand_total = grand_upload = 0

    for folder_rel, nth in plan:
        files = get_jpgs(FRAMES_BASE / folder_rel, nth)
        if files is None:
            print(f'{folder_rel:<42} {"NOT FOUND":>28}')
            continue
        all_files = get_jpgs(FRAMES_BASE / folder_rel, 1)
        strategy  = 'all frames' if nth == 1 else f'every {nth}th'
        print(f'{folder_rel:<42} {strategy:>12} {len(all_files):>7} {len(files):>7}')
        grand_total  += len(all_files)
        grand_upload += len(files)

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

    for folder_rel, nth in plan:
        files = get_jpgs(FRAMES_BASE / folder_rel, nth)
        if files is None:
            print(f'\n[SKIP] {folder_rel} — not found')
            continue

        print(f'\n{folder_rel} ({len(files)} frames)...')
        uploaded = failed = 0

        for img_path in files:
            try:
                project.upload(str(img_path))
                uploaded += 1
                total_uploaded += 1
                if uploaded % 25 == 0 or uploaded == len(files):
                    print(f'  {uploaded}/{len(files)}')
            except Exception as e:
                failed += 1
                total_failed += 1
                print(f'  [ERROR] {img_path.name}: {e}')
            time.sleep(0.05)

        print(f'  ✓ {uploaded} uploaded, {failed} failed')

    print(f'\n=== Done === Uploaded: {total_uploaded}  Failed: {total_failed}')


if __name__ == '__main__':
    main()
