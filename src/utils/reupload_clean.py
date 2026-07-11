"""
Step 1: Delete ALL images from coral-health-detection-video
Step 2: Re-upload everything — video97/98/102 every 5th frame, rest all frames

Run:
  python3 reupload_clean.py --delete-only    # just delete, check before re-uploading
  python3 reupload_clean.py --upload-only    # just re-upload (if already deleted)
  python3 reupload_clean.py                  # delete + re-upload in one go
"""

import requests
import time
import sys
import os
from pathlib import Path
from roboflow import Roboflow

# ── CONFIG ──────────────────────────────────────────────────
API_KEY   = 'yBumcV7KTs03GwWSPNa5'
WORKSPACE = 'arpithas-workspace'
PROJECT   = 'coral-health-detection-video'

FRAMES_BASE = Path.home() / 'coral_project' / 'VIDEO' / 'frames'

# All frame folders and whether to use every-5th-frame
UPLOAD_PLAN = {
    # CoralVOS with masks — all frames
    'coralvos/coralvos_video75':  {'every_nth': 1},
    'coralvos/coralvos_video79':  {'every_nth': 1},
    'coralvos/coralvos_video8':   {'every_nth': 1},
    # CoralVOS without masks — every 5th frame
    'coralvos/coralvos_video97':  {'every_nth': 5},
    'coralvos/coralvos_video98':  {'every_nth': 5},
    'coralvos/coralvos_video102': {'every_nth': 5},
    # NOAA — all frames
    'noaa1': {'every_nth': 1},
    'noaa2': {'every_nth': 1},
    'noaa3': {'every_nth': 1},
    'noaa4': {'every_nth': 1},
    'noaa5': {'every_nth': 1},
    'noaa6': {'every_nth': 1},
    'noaa7': {'every_nth': 1},
    # Pramukha — all frames
    'pramukha1': {'every_nth': 1},
    'pramukha2': {'every_nth': 1},
}

DELETE_ONLY  = '--delete-only'  in sys.argv
UPLOAD_ONLY  = '--upload-only'  in sys.argv
DRY_RUN      = '--dry-run'      in sys.argv
# ────────────────────────────────────────────────────────────

BASE_URL = f'https://api.roboflow.com/{WORKSPACE}/{PROJECT}'


# ══════════════════════════════════════════════════════════════
#  DELETE SECTION
# ══════════════════════════════════════════════════════════════

def get_all_image_ids():
    """Use the /search endpoint with empty query to list all images."""
    all_ids = []
    offset  = 0
    limit   = 200

    while True:
        resp = requests.get(
            f'{BASE_URL}/images',
            params={'api_key': API_KEY, 'offset': offset, 'limit': limit}
        )
        # Try search endpoint if images endpoint fails
        if resp.status_code != 200 or not resp.json().get('images'):
            resp = requests.get(
                f'{BASE_URL}/search',
                params={'api_key': API_KEY, 'query': '', 'offset': offset, 'limit': limit}
            )

        if resp.status_code != 200:
            print(f'[ERROR] {resp.status_code}: {resp.text[:200]}')
            break

        data   = resp.json()
        images = data.get('images', data.get('results', []))

        if not images:
            break

        all_ids.extend([img['id'] for img in images])
        print(f'  Found {len(all_ids)} images so far...')

        if len(images) < limit:
            break
        offset += limit
        time.sleep(0.2)

    return all_ids


def delete_all_images():
    print('\n── PHASE 1: DELETE ALL IMAGES ──────────────────────────')

    # Get total count from project info first
    proj = requests.get(BASE_URL, params={'api_key': API_KEY}).json()
    total = proj.get('project', {}).get('images', '?')
    print(f'Project reports {total} images total.')

    print('Fetching image IDs...')
    ids = get_all_image_ids()

    if not ids:
        print('[!] No images found via API. They may already be deleted.')
        print('    Or the listing endpoint is not returning results.')
        print('    → Go to Roboflow UI → Images tab → Select All → Delete')
        return 0

    print(f'\nFound {len(ids)} images to delete.')

    if DRY_RUN:
        print('[DRY RUN] Would delete all. Skipping.')
        return 0

    confirm = input(f'\nDelete ALL {len(ids)} images? Type YES: ').strip()
    if confirm != 'YES':
        print('Aborted.')
        sys.exit(0)

    deleted = 0
    failed  = 0
    for img_id in ids:
        resp = requests.delete(
            f'{BASE_URL}/images/{img_id}',
            params={'api_key': API_KEY}
        )
        if resp.status_code in (200, 204):
            deleted += 1
            if deleted % 100 == 0:
                print(f'  Deleted {deleted}/{len(ids)}...')
        else:
            failed += 1
        time.sleep(0.1)

    print(f'Deleted {deleted}, Failed {failed}')
    return deleted


# ══════════════════════════════════════════════════════════════
#  UPLOAD SECTION
# ══════════════════════════════════════════════════════════════

def get_sorted_jpgs(folder_path):
    """Return sorted list of .jpg files, filtering Zone.Identifier junk."""
    folder = Path(folder_path)
    if not folder.exists():
        return []
    files = sorted([
        f for f in folder.iterdir()
        if f.suffix.lower() == '.jpg'
        and 'Zone' not in f.name
    ])
    return files


def upload_all_frames(rf_project):
    print('\n── PHASE 2: RE-UPLOAD FRAMES ───────────────────────────')

    total_uploaded = 0
    total_skipped  = 0

    for folder_rel, config in UPLOAD_PLAN.items():
        folder_path = FRAMES_BASE / folder_rel
        every_nth   = config['every_nth']

        files = get_sorted_jpgs(folder_path)
        if not files:
            print(f'  [SKIP] {folder_rel} — folder empty or not found at {folder_path}')
            continue

        # Select every nth frame
        selected = files[::every_nth]
        skipped  = len(files) - len(selected)
        total_skipped += skipped

        tag = f'every-{every_nth}th' if every_nth > 1 else 'all-frames'
        print(f'\n  {folder_rel}: {len(files)} frames → uploading {len(selected)} ({tag})')

        if DRY_RUN:
            print(f'    [DRY RUN] Would upload {len(selected)} files')
            continue

        uploaded = 0
        for img_path in selected:
            try:
                rf_project.upload(str(img_path))
                uploaded += 1
                total_uploaded += 1
                if uploaded % 50 == 0:
                    print(f'    {uploaded}/{len(selected)} uploaded...')
            except Exception as e:
                print(f'    [ERROR] {img_path.name}: {e}')
            time.sleep(0.05)

        print(f'    ✓ {uploaded}/{len(selected)} uploaded from {folder_rel}')

    print(f'\nTotal uploaded : {total_uploaded}')
    print(f'Total skipped  : {total_skipped} (every-nth logic for video97/98/102)')


# ══════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════

def main():
    print('=== Coral Health Detection — Clean Re-Upload ===')
    if DRY_RUN:
        print('[DRY RUN MODE — nothing will be changed]\n')

    if not UPLOAD_ONLY:
        delete_all_images()
        if DELETE_ONLY:
            print('\nDelete phase done. Run with --upload-only to re-upload.')
            return
        print('\nWaiting 5 seconds before re-uploading...')
        time.sleep(5)

    # Init Roboflow
    rf = Roboflow(api_key=API_KEY)
    project = rf.workspace(WORKSPACE).project(PROJECT)

    upload_all_frames(project)

    print('\n=== All done! ===')
    print('Next: Team annotates the newly uploaded frames in Roboflow.')


if __name__ == '__main__':
    main()
