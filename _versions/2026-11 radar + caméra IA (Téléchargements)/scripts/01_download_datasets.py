"""Etape 1 : telechargement des datasets (aucune cle API / compte necessaire).

Sources (toutes publiques) :
  A) athkot/drone-vs-bird-synthetic-10k (Hugging Face, CC-BY-4.0)
     ~10k images, 4 classes deja au bon format : drone, bird, airplane, helicopter.
     /!\\ images SYNTHETIQUES (generees par IA) -> bon point de depart, mais on complete avec du reel.
  B) lgrzybowski/seraphim-drone-detection-dataset (Hugging Face, CC-BY-4.0)
     83k VRAIES photos de drones (classe unique). On ne prend qu'un lot (~20k images, 2 Go).
  C) Open Images V6 (Google, annotations CC-BY-4.0, images CC-BY-2.0)
     VRAIES photos d'oiseaux, avions et helicopteres avec boites englobantes.

    python scripts/01_download_datasets.py                 # tout (~5 Go)
    python scripts/01_download_datasets.py --skip seraphim # sans le gros lot de drones reels
    python scripts/01_download_datasets.py --oi-per-class 1500   # moins d'images Open Images
"""
from __future__ import annotations

import argparse
import csv
import io
import random
import sys
import urllib.request
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from huggingface_hub import hf_hub_download  # noqa: E402
from PIL import Image  # noqa: E402
from tqdm import tqdm  # noqa: E402

from skyloc import ROOT  # noqa: E402

RAW = ROOT / "data/raw"

# --- Open Images : identifiants de classes (filtrer sur le MID, pas sur le nom) ---
OI_CLASSES = {"/m/015p6": "bird", "/m/0cmf2": "airplane", "/m/09ct_": "helicopter"}
OI_CSV = {
    "train": "https://storage.googleapis.com/openimages/v6/oidv6-train-annotations-bbox.csv",
    "validation": "https://storage.googleapis.com/openimages/v5/validation-annotations-bbox.csv",
    "test": "https://storage.googleapis.com/openimages/v5/test-annotations-bbox.csv",
}
OI_IMG = "https://open-images-dataset.s3.amazonaws.com/{split}/{id}.jpg"
CLASS_ID = {"drone": 0, "bird": 1, "airplane": 2, "helicopter": 3}


def extract(zip_path: Path, dest: Path):
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as z:
        for m in tqdm(z.infolist(), desc=f"Extraction {zip_path.name}", unit="f"):
            z.extract(m, dest)


# ---------------------------------------------------------------- A) synthetique 4 classes
def get_athkot():
    dest = RAW / "athkot"
    if (dest / "ds_0012-yolo/data.yaml").exists():
        print("[athkot] deja present")
        return
    print("[athkot] telechargement (~400 Mo)...")
    z = hf_hub_download("athkot/drone-vs-bird-synthetic-10k", "yolo/dataset-yolo.zip",
                        repo_type="dataset", local_dir=RAW / "_hf")
    extract(Path(z), dest)


# ---------------------------------------------------------------- B) drones reels
def get_seraphim(batches: list[int]):
    repo = "lgrzybowski/seraphim-drone-detection-dataset"
    dest = RAW / "seraphim"
    if not (dest / "labels").exists():
        print("[seraphim] labels...")
        z = hf_hub_download(repo, "train/labels/batch_001.zip", repo_type="dataset", local_dir=RAW / "_hf")
        extract(Path(z), dest / "labels")
    for b in batches:
        flag = dest / f".batch_{b:03d}_ok"
        if flag.exists():
            print(f"[seraphim] lot {b} deja present")
            continue
        print(f"[seraphim] lot d'images {b} (~2 Go)...")
        z = hf_hub_download(repo, f"train/images/batch_{b:03d}.zip", repo_type="dataset", local_dir=RAW / "_hf")
        extract(Path(z), dest / "images")
        flag.touch()
        Path(z).unlink()   # libere la place, les images sont extraites


# ---------------------------------------------------------------- C) Open Images
def _stream_csv(url: str):
    with urllib.request.urlopen(url) as r:
        yield from csv.DictReader(io.TextIOWrapper(r, encoding="utf-8"))


def get_openimages(per_class: int, seed: int = 0):
    dest = RAW / "openimages"
    img_dir, lbl_dir = dest / "images", dest / "labels"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    # 1) lire les CSV d'annotations et garder nos 3 classes
    boxes: dict[tuple[str, str], list] = defaultdict(list)   # (split, image_id) -> boites
    bad: set[tuple[str, str]] = set()
    for split, url in OI_CSV.items():
        desc = f"Lecture annotations OI {split}" + (" (2,2 Go en streaming, ~2 min)" if split == "train" else "")
        for row in tqdm(_stream_csv(url), desc=desc, unit=" lignes", mininterval=2):
            cls = OI_CLASSES.get(row["LabelName"])
            if cls is None:
                continue
            key = (split, row["ImageID"])
            # dessins/jouets (IsDepiction) et boites de groupe (une boite pour toute une nuee) -> on ecarte l'image
            if row["IsDepiction"] == "1" or row["IsGroupOf"] == "1":
                bad.add(key)
                continue
            x1, x2, y1, y2 = (float(row[k]) for k in ("XMin", "XMax", "YMin", "YMax"))
            boxes[key].append((CLASS_ID[cls], (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1))
    for k in bad:
        boxes.pop(k, None)

    # 2) choisir au plus `per_class` images par classe (helico = classe rare -> on prend tout)
    rng = random.Random(seed)
    by_class: dict[int, list] = defaultdict(list)
    for key, bxs in boxes.items():
        for c in {b[0] for b in bxs}:
            by_class[c].append(key)
    chosen: set = set()
    for c in sorted(by_class, key=lambda c: len(by_class[c])):   # classes rares d'abord
        keys = sorted(by_class[c])
        rng.shuffle(keys)
        already = sum(1 for k in keys if k in chosen)
        chosen.update(keys[: max(0, per_class - already)])
    print("[openimages] images retenues :", len(chosen),
          {n: sum(1 for k in chosen if any(b[0] == i for b in boxes[k])) for n, i in CLASS_ID.items() if i})

    # 3) telecharger les images (redimensionnees a 1024 px max) + ecrire les labels YOLO
    def fetch(key):
        split, iid = key
        out = img_dir / f"{split}_{iid}.jpg"
        if not out.exists():
            try:
                with urllib.request.urlopen(OI_IMG.format(split=split, id=iid), timeout=30) as r:
                    im = Image.open(io.BytesIO(r.read())).convert("RGB")
                im.thumbnail((1024, 1024))
                im.save(out, quality=90)
            except Exception as e:  # image supprimee de S3, timeout...
                return f"{iid}: {e}"
        (lbl_dir / f"{split}_{iid}.txt").write_text(
            "\n".join(f"{c} {x:.6f} {y:.6f} {w:.6f} {h:.6f}" for c, x, y, w, h in boxes[key]) + "\n")
        return None

    with ThreadPoolExecutor(32) as ex:
        errors = [e for e in tqdm(ex.map(fetch, sorted(chosen)), total=len(chosen),
                                  desc="Telechargement images OI", unit="img") if e]
    if errors:
        print(f"[openimages] {len(errors)} images indisponibles (ignorees)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip", nargs="*", default=[], choices=["athkot", "seraphim", "openimages"])
    ap.add_argument("--seraphim-batches", nargs="*", type=int, default=[1], help="lots 1..4 (~2 Go chacun)")
    ap.add_argument("--oi-per-class", type=int, default=3000, help="images Open Images max par classe")
    args = ap.parse_args()
    RAW.mkdir(parents=True, exist_ok=True)
    if "athkot" not in args.skip:
        get_athkot()
    if "openimages" not in args.skip:
        get_openimages(args.oi_per_class)
    if "seraphim" not in args.skip:
        get_seraphim(args.seraphim_batches)
    print("\nOK. Etape suivante : python scripts/02_build_dataset.py")


if __name__ == "__main__":
    main()
