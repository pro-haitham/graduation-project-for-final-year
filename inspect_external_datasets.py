import os
import glob
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Set

DATASET_DIR = r"D:\dataset"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv"}


def is_unsafe_zip_path(member_name: str) -> bool:
    normalized = member_name.replace("\\", "/")
    if normalized.startswith("/") or (len(normalized) >= 2 and normalized[1] == ":"):
        return True
    return ".." in Path(normalized).parts


def inspect_archives(dataset_dir: str) -> None:
    zips = sorted(glob.glob(os.path.join(dataset_dir, "*.zip")))
    if not zips:
        print(f"[ERROR] No .zip files found in {dataset_dir}")
        return

    print(f"Found {len(zips)} ZIP archives in {dataset_dir}\n")
    for zpath in zips:
        fname = os.path.basename(zpath)
        size_mb = os.path.getsize(zpath) / (1024 * 1024)
        print("=" * 75)
        print(f"ARCHIVE: {fname} ({size_mb:.1f} MB)")

        try:
            with zipfile.ZipFile(zpath, "r") as zf:
                infos = zf.infolist()
                ext_counts: Counter = Counter()
                folder_media: Dict[str, int] = defaultdict(int)
                unsafe_entries = 0
                nested_zips: Set[str] = set()

                for info in infos:
                    if info.is_dir():
                        continue
                    if is_unsafe_zip_path(info.filename):
                        unsafe_entries += 1

                    ext = Path(info.filename).suffix.lower()
                    ext_counts[ext] += 1

                    if ext in {".zip", ".z01", ".z02", ".tar", ".gz", ".rar", ".7z"}:
                        nested_zips.add(info.filename)

                    if ext in IMAGE_EXTS or ext in VIDEO_EXTS:
                        parts = Path(info.filename).parts
                        # Group by up to first 3 directory levels to reveal class folders
                        key = "/".join(parts[: min(3, len(parts) - 1)]) or "<root>"
                        folder_media[key] += 1

                print(f"  Total files : {sum(ext_counts.values())}")
                print(f"  Extensions  : {dict(ext_counts.most_common(8))}")
                if unsafe_entries:
                    print(f"  [SECURITY]  : {unsafe_entries} path-traversal entries detected!")
                if nested_zips:
                    sample_nested = sorted(nested_zips)[:6]
                    print(f"  Nested Zips : {len(nested_zips)} (sample: {sample_nested})")

                print("  Top Media Folders (up to 12):")
                for folder, cnt in sorted(folder_media.items(), key=lambda x: -x[1])[:12]:
                    print(f"    - {folder}: {cnt} files")
                if not folder_media:
                    print("    - [No direct image/video files found]")
        except zipfile.BadZipFile:
            print("  [ERROR] Corrupted or incomplete ZIP archive.")
        except Exception as exc:
            print(f"  [ERROR] Could not inspect archive: {exc}")


if __name__ == "__main__":
    inspect_archives(DATASET_DIR)
