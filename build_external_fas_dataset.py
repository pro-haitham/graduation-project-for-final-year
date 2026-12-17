import os
import json
import random
import hashlib
import zipfile
from pathlib import Path
from collections import defaultdict
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np

DATASET_DIR = r"D:\dataset"
OUTPUT_DIR = Path("data/external_fas_dataset")
YUNET_MODEL = "models/face_detection_yunet_2023mar.onnx"

MAX_ENTRY_BYTES = 25 * 1024 * 1024  # 25 MB guard per image entry
CROP_SIZE = (224, 224)
MIN_FACE_PX = 40
SEED = 42

# Balanced target caps per split and class (live / spoof)
SPLIT_CAPS = {
    "train": {"live": 1200, "spoof": 1200},
    "val":   {"live": 250,  "spoof": 250},
    "test":  {"live": 350,  "spoof": 350},
}


def is_safe_zip_member(name: str) -> bool:
    norm = name.replace("\\", "/")
    if norm.startswith("/") or (len(norm) >= 2 and norm[1] == ":"):
        return False
    return ".." not in Path(norm).parts


def classify_member(archive_name: str, member_path: str) -> Optional[Tuple[str, str]]:
    """
    Maps (archive_name, internal_path) -> (split_hint, label)
    split_hint: 'train_pool' (split into train/val) or 'test' (strictly isolated)
    label: 'live' or 'spoof'
    """
    p = member_path.replace("\\", "/").lower()
    if not p.endswith((".jpg", ".jpeg", ".png")):
        return None

    if archive_name == "archive3.zip":
        if "image/train_photo/live/" in p:
            return ("train_pool", "live")
        if "image/train_photo/not_live/" in p:
            return ("train_pool", "spoof")
        if "image/test_photo/live/" in p:
            return ("test", "live")
        if "image/test_photo/not_live/" in p:
            return ("test", "spoof")

    elif archive_name == "Liveness-Detection-main.zip":
        if "dataset/live/" in p:
            return ("train_pool", "live")
        if "dataset/spoof/" in p:
            return ("train_pool", "spoof")

    elif archive_name == "MSU-MFSD-master.zip":
        if "pics/real/" in p:
            return ("train_pool", "live")
        if "pics/attack/" in p:
            return ("train_pool", "spoof")

    return None


def crop_primary_face(detector: cv2.FaceDetectorYN, img: np.ndarray) -> Optional[np.ndarray]:
    h, w = img.shape[:2]
    if h < MIN_FACE_PX or w < MIN_FACE_PX:
        return None

    # Downscale oversized photos before YuNet for speed and consistent detection
    scale = 1.0
    max_dim = max(h, w)
    if max_dim > 1024:
        scale = 1024.0 / max_dim
        work = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    else:
        work = img

    wh, ww = work.shape[:2]
    detector.setInputSize((ww, wh))
    _, faces = detector.detect(work)
    if faces is None or len(faces) == 0:
        return None

    # Pick highest-confidence face
    best = max(faces, key=lambda r: float(r[-1]))
    x, y, bw, bh = [int(round(v / scale)) for v in best[:4]]

    if bw < MIN_FACE_PX or bh < MIN_FACE_PX:
        return None

    # Add 15% contextual border (captures screen bezels / paper edges for FAS)
    pad_x = int(bw * 0.15)
    pad_y = int(bh * 0.15)
    x1 = max(0, x - pad_x)
    y1 = max(0, y - pad_y)
    x2 = min(w, x + bw + pad_x)
    y2 = min(h, y + bh + pad_y)

    crop = img[y1:y2, x1:x2]
    if crop.size == 0:
        return None
    return cv2.resize(crop, CROP_SIZE, interpolation=cv2.INTER_AREA)


def main() -> None:
    if not os.path.exists(YUNET_MODEL):
        raise FileNotFoundError(f"YuNet model not found at {YUNET_MODEL}")

    detector = cv2.FaceDetectorYN.create(
        YUNET_MODEL, "", (320, 320), score_threshold=0.65, nms_threshold=0.3, top_k=5000
    )

    for split in ("train", "val", "test"):
        for cls in ("live", "spoof"):
            (OUTPUT_DIR / split / cls).mkdir(parents=True, exist_ok=True)

    target_archives = [
        "Liveness-Detection-main.zip",
        "MSU-MFSD-master.zip",
        "archive3.zip",
    ]

    # Collect candidate entries grouped by (split_hint, label)
    candidates: Dict[Tuple[str, str], List[Tuple[str, str]]] = defaultdict(list)
    for arc_name in target_archives:
        arc_path = os.path.join(DATASET_DIR, arc_name)
        if not os.path.exists(arc_path):
            print(f"[WARN] Missing archive: {arc_path}")
            continue
        with zipfile.ZipFile(arc_path, "r") as zf:
            for info in zf.infolist():
                if info.is_dir() or info.file_size <= 0 or info.file_size > MAX_ENTRY_BYTES:
                    continue
                if not is_safe_zip_member(info.filename):
                    continue
                mapped = classify_member(arc_name, info.filename)
                if mapped:
                    candidates[mapped].append((arc_path, info.filename))

    rng = random.Random(SEED)
    for key in candidates:
        rng.shuffle(candidates[key])

    seen_hashes = set()
    counts = {s: {"live": 0, "spoof": 0} for s in ("train", "val", "test")}
    source_stats: Dict[str, int] = defaultdict(int)
    skipped_no_face = 0
    skipped_dup = 0

    # Open ZIP handles once for fast streaming
    open_zips = {
        os.path.join(DATASET_DIR, a): zipfile.ZipFile(os.path.join(DATASET_DIR, a), "r")
        for a in target_archives
        if os.path.exists(os.path.join(DATASET_DIR, a))
    }

    try:
        # Process strictly isolated test split first, then train/val pool
        for (split_hint, label), items in [
            (("test", "live"), candidates[("test", "live")]),
            (("test", "spoof"), candidates[("test", "spoof")]),
            (("train_pool", "live"), candidates[("train_pool", "live")]),
            (("train_pool", "spoof"), candidates[("train_pool", "spoof")]),
        ]:
            print(f"\n[INGEST] Processing {split_hint} / {label} ({len(items)} candidates)...")
            for arc_path, member in items:
                if split_hint == "test":
                    if counts["test"][label] >= SPLIT_CAPS["test"][label]:
                        break
                    target_split = "test"
                else:
                    need_train = counts["train"][label] < SPLIT_CAPS["train"][label]
                    need_val = counts["val"][label] < SPLIT_CAPS["val"][label]
                    if not need_train and not need_val:
                        break
                    # Fill val at ~17% ratio until val cap is met
                    if need_val and (not need_train or counts["val"][label] * 5 <= counts["train"][label]):
                        target_split = "val"
                    else:
                        target_split = "train"

                raw_bytes = open_zips[arc_path].read(member)
                digest = hashlib.sha256(raw_bytes).hexdigest()
                if digest in seen_hashes:
                    skipped_dup += 1
                    continue
                seen_hashes.add(digest)

                arr = np.frombuffer(raw_bytes, dtype=np.uint8)
                img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if img is None:
                    continue

                crop = crop_primary_face(detector, img)
                if crop is None:
                    skipped_no_face += 1
                    continue

                arc_tag = Path(arc_path).stem.replace(" ", "_")
                out_name = f"{arc_tag}_{digest[:12]}.jpg"
                out_path = OUTPUT_DIR / target_split / label / out_name
                cv2.imwrite(str(out_path), crop, [int(cv2.IMWRITE_JPEG_QUALITY), 95])

                counts[target_split][label] += 1
                source_stats[f"{arc_tag}:{target_split}:{label}"] += 1

                total_done = sum(counts[s][c] for s in counts for c in ("live", "spoof"))
                if total_done % 250 == 0:
                    print(f"  Progress: {total_done} cropped faces saved | counts={counts}")
    finally:
        for zf in open_zips.values():
            zf.close()

    manifest = {
        "seed": SEED,
        "crop_size": list(CROP_SIZE),
        "counts": counts,
        "skipped_duplicates": skipped_dup,
        "skipped_no_face": skipped_no_face,
        "source_breakdown": dict(sorted(source_stats.items())),
    }
    manifest_path = OUTPUT_DIR / "dataset_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print("\n=========================================================================")
    print(" EXTERNAL FAS DATASET BUILT (YUNET CROPPED + SHA-256 DEDUPLICATED)")
    print("=========================================================================")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
