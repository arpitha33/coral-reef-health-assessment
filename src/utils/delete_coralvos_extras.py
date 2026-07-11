"""
Bulk Delete CoralVOS Extra Frames from Roboflow
------------------------------------------------
Deletes all images from video97, video98, video102 in the
coral-health-detection-video project, so you can re-upload
every 5th frame cleanly.

Run with:  python3 delete_coralvos_extras.py
Add --dry-run flag to preview without deleting anything.
"""

import requests
import time
import sys

# ── CONFIG ──────────────────────────────────────────────────
API_KEY   = 'yBumcV7KTs03GwWSPNa5'
WORKSPACE = 'arpithas-workspace'
PROJECT   = 'coral-health-detection-video'

# Only images whose filename contains one of these strings will be deleted
TARGET_VIDEOS = ['video97', 'video98', 'video102']

DRY_RUN = '--dry-run' in sys.argv   # pass --dry-run to preview only
# ────────────────────────────────────────────────────────────

BASE = f'https://api.roboflow.com/{WORKSPACE}/{PROJECT}'
HEADERS = {'Content-Type': 'application/json'}


def fetch_all_images():
    """Page through the Roboflow images endpoint and return every image dict."""
    all_images = []
    offset = 0
    limit  = 200          # max Roboflow allows per page

    while True:
        resp = requests.get(
            f'{BASE}/images',
            params={'api_key': API_KEY, 'offset': offset, 'limit': limit}
        )
        if resp.status_code != 200:
            print(f'[ERROR] Could not fetch images: {resp.status_code} {resp.text}')
            sys.exit(1)

        data   = resp.json()
        images = data.get('images', [])
        all_images.extend(images)

        print(f'  Fetched {len(all_images)} images so far (offset={offset})...')

        # Stop when we get fewer results than the page size
        if len(images) < limit:
            break
        offset += limit
        time.sleep(0.2)   # be polite to the API

    return all_images


def should_delete(image):
    """Return True if this image belongs to a target video."""
    name = image.get('name', '') or image.get('file_name', '')
    return any(vid in name for vid in TARGET_VIDEOS)


def delete_image(image_id):
    resp = requests.delete(
        f'{BASE}/images/{image_id}',
        params={'api_key': API_KEY}
    )
    return resp.status_code, resp.text


def main():
    mode = 'DRY RUN' if DRY_RUN else 'LIVE DELETE'
    print(f'\n=== Roboflow Bulk Delete ({mode}) ===')
    print(f'Project : {WORKSPACE}/{PROJECT}')
    print(f'Targets : {TARGET_VIDEOS}\n')

    print('Fetching all images from Roboflow...')
    all_images = fetch_all_images()
    print(f'\nTotal images in project : {len(all_images)}')

    # Filter to only the ones we want to delete
    to_delete = [img for img in all_images if should_delete(img)]
    skip_count = len(all_images) - len(to_delete)

    print(f'Images to DELETE        : {len(to_delete)}')
    print(f'Images to KEEP          : {skip_count}')

    if not to_delete:
        print('\nNothing to delete. Exiting.')
        return

    # Show a preview of what will be deleted
    print('\nSample of images marked for deletion (first 10):')
    for img in to_delete[:10]:
        print(f'  id={img["id"]}  name={img.get("name", "?")}')
    if len(to_delete) > 10:
        print(f'  ... and {len(to_delete) - 10} more')

    if DRY_RUN:
        print('\n[DRY RUN] No images were deleted.')
        print('Remove --dry-run flag to actually delete.')
        return

    # Confirm before deleting
    print(f'\nAbout to permanently delete {len(to_delete)} images.')
    confirm = input('Type YES to confirm: ').strip()
    if confirm != 'YES':
        print('Aborted.')
        return

    # Delete loop
    print('\nDeleting...')
    deleted = 0
    failed  = 0

    for i, img in enumerate(to_delete):
        img_id   = img['id']
        img_name = img.get('name', img_id)

        status, text = delete_image(img_id)

        if status in (200, 204):
            deleted += 1
            if deleted % 50 == 0 or deleted == len(to_delete):
                print(f'  [{deleted}/{len(to_delete)}] Deleted {img_name}')
        else:
            failed += 1
            print(f'  [FAILED] {img_name} — {status}: {text}')

        time.sleep(0.15)   # ~6 req/sec — stays within rate limits

    print(f'\n=== Done ===')
    print(f'Deleted : {deleted}')
    print(f'Failed  : {failed}')
    print(f'Kept    : {skip_count}')

    if failed == 0:
        print('\nAll target images deleted successfully.')
        print('You can now run upload_extra.py with every-5th-frame logic.')


if __name__ == '__main__':
    main()
