"""Prepare extra crops (rice, wheat) that are not in PlantVillage.

Sources (both CC-BY-4.0, downloaded into dataset/extra_download/):
  * ipartzix/Crop_Disease_Image_Dataset (Hugging Face)        rice: brown spot, leaf blast, healthy
                                                              wheat: brown rust, yellow rust, healthy
  * Project-AgML/rice_leaf_disease_classification_india       rice: bacterial blight, blast, brown spot, tungro

Output:
  dataset/extra/<Crop>___<Disease>/<source>_<name>.jpg   (re-encoded JPEG, exact duplicates removed)
  dataset/splits/extra_train.txt, extra_test.txt        group-aware 80/20 split
  dataset/extra/SOURCES.md                              attribution

Near-duplicates (the same photo flipped, brightened, re-saved...) are grouped with a perceptual hash
(dHash, Hamming distance <= 6, plus its mirror image) and each group goes entirely to train or to test,
the same idea as PlantVillage's leaf-grouped split, so test accuracy is not inflated by copies.

    python training/prepare_extra_data.py
"""
from __future__ import annotations

import hashlib
import io
import shutil
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DL = ROOT / "dataset" / "extra_download"
OUT = ROOT / "dataset" / "extra"
SPLITS = ROOT / "dataset" / "splits"
SEED, TEST_FRAC, HAMMING = 42, 0.2, 6

IPARTZIX = {  # source folder -> our class name
    "Rice___Brown_Spot": "Rice___Brown_spot",
    "Rice___Leaf_Blast": "Rice___Leaf_blast",
    "Rice___Healthy": "Rice___healthy",
    "Wheat___Brown_Rust": "Wheat___Brown_rust",
    "Wheat___Yellow_Rust": "Wheat___Yellow_rust",
    "Wheat___Healthy": "Wheat___healthy",
}
AGML_INDIA = ["Rice___Bacterial_leaf_blight", "Rice___Leaf_blast", "Rice___Brown_spot", "Rice___Tungro"]  # label ids 0..3


def dhash(img: np.ndarray) -> int:
    g = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (9, 8), interpolation=cv2.INTER_AREA)
    bits = (g[:, 1:] > g[:, :-1]).ravel()
    return int("".join("1" if b else "0" for b in bits), 2)


def iter_sources():
    """Yield (class_name, source_tag, original_name, bgr_image)."""
    base = DL / "ipartzix"
    for folder, cls in IPARTZIX.items():
        for p in sorted((base / folder).glob("*")):
            if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp", ".webp"):
                img = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)
                if img is not None:
                    yield cls, "ipz", p.stem, img
    pq = DL / "agml_rice_india" / "data" / "train-00000-of-00001.parquet"
    if pq.exists():
        import pyarrow.parquet as pqm
        t = pqm.read_table(pq)
        imgs, labels = t.column("image").to_pylist(), t.column("label").to_pylist()
        for i, (im, lab) in enumerate(zip(imgs, labels)):
            img = cv2.imdecode(np.frombuffer(im["bytes"], np.uint8), cv2.IMREAD_COLOR)
            if img is not None:
                yield AGML_INDIA[lab], "agml", Path(im.get("path") or f"img{i}").stem, img


def group_near_duplicates(hashes: np.ndarray) -> np.ndarray:
    """Union-find over pairs whose dHash Hamming distance <= HAMMING. Returns a group id per image."""
    n = len(hashes)
    parent = np.arange(n)

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    h = hashes.astype(np.uint64)
    for i in range(n):
        x = np.bitwise_xor(h[i + 1:], h[i])
        # popcount of uint64 via byte view
        d = np.unpackbits(x.view(np.uint8).reshape(-1, 8), axis=1).sum(1)
        for j in np.nonzero(d <= HAMMING)[0] + i + 1:
            ri, rj = find(i), find(j)
            if ri != rj:
                parent[rj] = ri
    return np.array([find(i) for i in range(n)])


def main():
    if not DL.exists():
        raise SystemExit(f"{DL} not found - download the sources first (see dataset/README.md)")
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)

    seen_md5, rows = set(), []
    dup_exact = 0
    for cls, src, name, img in iter_sources():
        h, w = img.shape[:2]
        if min(h, w) > 384:  # shrink large photos but keep the aspect ratio (never squash)
            s = 384 / min(h, w)
            img = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
        ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        md5 = hashlib.md5(cv2.resize(img, (64, 64)).tobytes()).hexdigest()
        if md5 in seen_md5:
            dup_exact += 1
            continue
        seen_md5.add(md5)
        safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in name)[:60]
        rel = f"{cls}/{src}_{safe}_{len(rows)}.jpg"
        (OUT / cls).mkdir(exist_ok=True)
        enc.tofile(str(OUT / rel))
        # hash the image and its mirror so flipped copies land in the same group
        rows.append((rel, cls, dhash(img), dhash(cv2.flip(img, 1))))
    print(f"kept {len(rows)} images, removed {dup_exact} exact duplicates")

    hashes = np.array([r[2] for r in rows] + [r[3] for r in rows], dtype=np.uint64)
    groups = group_near_duplicates(hashes)
    n = len(rows)
    # merge the image's group with its mirror's group
    parent = {}
    def f(a):
        while parent.get(a, a) != a:
            a = parent[a]
        return a
    for i in range(n):
        a, b = f(groups[i]), f(groups[i + n])
        if a != b:
            parent[b] = a
    gid = np.array([f(groups[i]) for i in range(n)])
    print(f"{len(set(gid))} near-duplicate groups (largest has {max(np.bincount(np.unique(gid, return_inverse=True)[1]))} images)")

    # group-aware stratified split: assign whole groups, per class, until ~20% of the class is in test
    rng = np.random.default_rng(SEED)
    by_cls = defaultdict(lambda: defaultdict(list))
    for i, (rel, cls, *_ ) in enumerate(rows):
        by_cls[cls][gid[i]].append(rel)
    train, test = [], []
    for cls, gmap in sorted(by_cls.items()):
        keys = list(gmap)
        rng.shuffle(keys)
        total, n_test = sum(len(v) for v in gmap.values()), 0
        for k in keys:
            if n_test < TEST_FRAC * total:
                test.extend(gmap[k])
                n_test += len(gmap[k])
            else:
                train.extend(gmap[k])
    SPLITS.mkdir(parents=True, exist_ok=True)
    (SPLITS / "extra_train.txt").write_text("\n".join(sorted(train)) + "\n")
    (SPLITS / "extra_test.txt").write_text("\n".join(sorted(test)) + "\n")

    counts = defaultdict(lambda: [0, 0])
    for r in train: counts[r.split("/")[0]][0] += 1
    for r in test: counts[r.split("/")[0]][1] += 1
    print(f"{'class':32s} train  test")
    for c, (a, b) in sorted(counts.items()):
        print(f"{c:32s} {a:5d} {b:5d}")

    (OUT / "SOURCES.md").write_text(
        "# Extra crops: sources and licences\n\n"
        "* **ipartzix/Crop_Disease_Image_Dataset** (Hugging Face, CC-BY-4.0): rice brown spot, rice leaf blast, rice healthy, "
        "wheat brown rust, wheat yellow rust, wheat healthy. https://huggingface.co/datasets/ipartzix/Crop_Disease_Image_Dataset\n"
        "* **Project-AgML/rice_leaf_disease_classification_india** (Hugging Face / AgML, CC-BY-4.0): rice bacterial blight, "
        "blast, brown spot, tungro. https://huggingface.co/datasets/Project-AgML/rice_leaf_disease_classification_india\n\n"
        "Images were re-encoded, exact duplicates removed, and near-duplicates grouped (dHash) so that each group is "
        "entirely in train or in test.\n")


if __name__ == "__main__":
    main()
