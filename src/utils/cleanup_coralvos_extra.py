import requests
import re
import argparse
import time

API_KEY       = "yBumcV7KTs03GwWSPNa5"
WORKSPACE     = "arpithas-workspace"
PROJECT       = "coral-health-detection-video"
TARGET_VIDEOS = ["video97", "video98", "video102"]
KEEP_EVERY_N  = 5

BASE_URL = f"https://api.roboflow.com/{WORKSPACE}/{PROJECT}"

def fetch_all_images():
    all_images = []
    splits = ["train", "valid", "test", "unassigned"]
    for split in splits:
        offset = 0
        while True:
            resp = requests.get(f"{BASE_URL}/images", params={"api_key": API_KEY, "split": split, "offset": offset, "limit": 100})
            if resp.status_code != 200:
                break
            images = resp.json().get("images", [])
            if not images:
                break
            for img in images:
                img["_split"] = split
            all_images.extend(images)
            offset += 100
            if len(images) < 100:
                break
    return all_images

def get_frame_number(filename):
    match = re.search(r'(\d{4,6})', filename)
    return int(match.group(1)) if match else None

def belongs_to_target(filename):
    for v in TARGET_VIDEOS:
        if v in filename.lower():
            return v
    return None

def main(dry_run=True):
    print("=" * 50)
    print(f"Mode: {'DRY RUN' if dry_run else 'LIVE DELETE'}")
    print("=" * 50)
    print("\nFetching images from Roboflow...")
    all_images = fetch_all_images()
    print(f"Total images found: {len(all_images)}")

    print("\nSample filenames:")
    for img in all_images[:5]:
        print(f"  {img.get('name')}")

    to_delete, to_keep = [], []

    for img in all_images:
        name = img.get("name", "")
        video = belongs_to_target(name)
        if not video:
            continue
        frame_num = get_frame_number(name)
        if frame_num is None:
            print(f"  [SKIP] cant parse: {name}")
            continue
        if frame_num % KEEP_EVERY_N == 0:
            to_keep.append((name, img["id"], video))
        else:
            to_delete.append((name, img["id"], video))

    print("\nSummary:")
    for v in TARGET_VIDEOS:
        k = sum(1 for _, _, vid in to_keep if vid == v)
        d = sum(1 for _, _, vid in to_delete if vid == v)
        print(f"  {v} → Keep: {k} | Delete: {d}")
    print(f"\n  TOTAL KEEP  : {len(to_keep)}")
    print(f"  TOTAL DELETE: {len(to_delete)}")

    if dry_run:
        print("\nDry run done. Run with --delete to actually delete.")
        return

    confirm = input(f"\nType YES to delete {len(to_delete)} images: ").strip()
    if confirm != "YES":
        print("Aborted.")
        return

    deleted, failed = 0, 0
    for name, img_id, video in to_delete:
        resp = requests.delete(f"{BASE_URL}/images/{img_id}", params={"api_key": API_KEY})
        if resp.status_code in [200, 204]:
            deleted += 1
        else:
            print(f"  [FAIL] {name} → {resp.status_code}")
            failed += 1
        time.sleep(0.05)
        if deleted % 100 == 0 and deleted > 0:
            print(f"  {deleted}/{len(to_delete)} deleted...")

    print(f"\nDone. Deleted: {deleted} | Failed: {failed}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--delete", action="store_true")
    args = parser.parse_args()
    main(dry_run=not args.delete)
