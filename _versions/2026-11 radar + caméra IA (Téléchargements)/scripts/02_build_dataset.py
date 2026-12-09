"""Etape 2 : fusion des sources en un seul dataset YOLO equilibre -> data/skyloc/

    python scripts/02_build_dataset.py
    python scripts/02_build_dataset.py --seraphim-max 6000 --synthetic-max 10000

Decoupage :
  - train : un peu de tout (synthetique + reel)
  - val / test : majoritairement des images REELLES (c'est ce qui compte en vrai),
    + la partie validation du synthetique dans val.
Les fichiers sont lies en "hard link" (aucune copie, aucun espace disque en plus)
quand c'est possible, sinon copies.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import random
import shutil
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import yaml  # noqa: E402
from tqdm import tqdm  # noqa: E402

from skyloc import ROOT, load_config  # noqa: E402

RAW = ROOT / "data/raw"
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def split_of(name: str, val=0.10, test=0.10) -> str:
    """Decoupage deterministe (toujours le meme pour une image donnee)."""
    h = int(hashlib.md5(name.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "val" if h < val else "test" if h < val + test else "train"


def pairs(img_dir: Path, lbl_dir: Path):
    for p in sorted(img_dir.iterdir()):
        if p.suffix.lower() in IMG_EXT:
            lbl = lbl_dir / (p.stem + ".txt")
            if lbl.exists():
                yield p, lbl


def place(src: Path, dst: Path):
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "data/skyloc"))
    ap.add_argument("--seraphim-max", type=int, default=8000, help="nb max de photos de drones reels")
    ap.add_argument("--synthetic-max", type=int, default=100000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    classes = load_config()["classes"]
    rng = random.Random(args.seed)
    out = Path(args.out)
    if out.exists():
        shutil.rmtree(out)
    for s in ("train", "val", "test"):
        (out / "images" / s).mkdir(parents=True)
        (out / "labels" / s).mkdir(parents=True)

    items: list[tuple[str, Path, Path, str]] = []   # (split, image, label, source)

    # A) synthetique : on garde son decoupage d'origine (train / val), jamais en test
    syn = RAW / "athkot/ds_0012-yolo"
    if syn.exists():
        lst = []
        for s_in, s_out in (("train", "train"), ("val", "val")):
            lst += [(s_out, i, l, "synth") for i, l in pairs(syn / "images" / s_in, syn / "labels" / s_in)]
        rng.shuffle(lst)
        items += lst[: args.synthetic_max]

    # B) drones reels (seraphim) : sous-echantillon pour ne pas ecraser les autres classes
    ser = RAW / "seraphim"
    if (ser / "images").exists():
        lst = list(pairs(ser / "images", ser / "labels"))
        rng.shuffle(lst)
        items += [(split_of("ser" + i.name), i, l, "seraphim") for i, l in lst[: args.seraphim_max]]

    # C) Open Images reel (oiseaux / avions / helicos)
    oi = RAW / "openimages"
    if (oi / "images").exists():
        items += [(split_of("oi" + i.name), i, l, "openimages") for i, l in pairs(oi / "images", oi / "labels")]

    if not items:
        raise SystemExit("Aucune donnee dans data/raw - lancez d'abord scripts/01_download_datasets.py")

    stats: dict[str, Counter] = {s: Counter() for s in ("train", "val", "test")}
    src_stats: dict[str, Counter] = {s: Counter() for s in ("train", "val", "test")}
    for split, img, lbl, src in tqdm(items, desc="Construction du dataset", unit="img"):
        name = f"{src}_{img.stem}"
        place(img, out / "images" / split / (name + img.suffix.lower()))
        lines = [l for l in lbl.read_text().splitlines() if l.strip()]
        (out / "labels" / split / (name + ".txt")).write_text("\n".join(lines) + ("\n" if lines else ""))
        for l in lines:
            stats[split][classes[int(l.split()[0])]] += 1
        src_stats[split][src] += 1

    yaml_path = out / "dataset.yaml"
    with open(yaml_path, "w", encoding="utf-8") as f:
        yaml.safe_dump({"path": str(out.resolve()).replace("\\", "/"), "train": "images/train",
                        "val": "images/val", "test": "images/test",
                        "names": {i: c for i, c in enumerate(classes)}}, f, sort_keys=False)

    print("\n=== Dataset construit ===")
    for s in ("train", "val", "test"):
        print(f"{s:5s} images={sum(src_stats[s].values()):6d} {dict(src_stats[s])}")
        print(f"      boites : {dict(stats[s])}")
    print(f"\n{yaml_path}\nEtape suivante : python scripts/03_train.py")


if __name__ == "__main__":
    main()
