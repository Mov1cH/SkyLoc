"""Etape 3 : entrainement du detecteur YOLO sur data/skyloc/dataset.yaml.

    python scripts/03_train.py                    # entrainement standard (yolo11s, 640px)
    python scripts/03_train.py --epochs 5 --fraction 0.1   # essai rapide pour verifier que tout marche
    python scripts/03_train.py --model yolo11m.pt --imgsz 960   # plus precis, plus lent

Sur une RTX 4070 (12 Go) : yolo11s / 640px / batch 32 ~ quelques minutes par epoch selon la taille du dataset.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ultralytics import YOLO  # noqa: E402

from skyloc import ROOT  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data/skyloc/dataset.yaml"))
    ap.add_argument("--model", default="yolo11s.pt", help="poids pre-entraines COCO (transfer learning)")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=-1, help="-1 = auto selon la VRAM")
    ap.add_argument("--fraction", type=float, default=1.0, help="fraction du dataset utilisee")
    ap.add_argument("--device", default="0")
    ap.add_argument("--name", default="train")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    model = YOLO(args.model)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        fraction=args.fraction,
        device=args.device,
        workers=args.workers,
        project=str(ROOT / "runs/skyloc"),
        name=args.name,
        exist_ok=True,
        patience=15,          # arret anticipe si plus de progres
        cos_lr=True,
        close_mosaic=10,
        # augmentations adaptees au ciel : pas de retournement vertical (le ciel est en haut),
        # variations de luminosite/couleur fortes (soleil, nuages, contre-jour)
        fliplr=0.5, flipud=0.0,
        hsv_h=0.015, hsv_s=0.6, hsv_v=0.5,
        degrees=5.0, scale=0.6, translate=0.1,
        mosaic=1.0, mixup=0.1,
        plots=True,
    )
    best = ROOT / "runs/skyloc" / args.name / "weights/best.pt"
    print(f"\nModele entraine : {best}")
    print("Evaluer :  python scripts/04_evaluate.py")
    print("Lancer  :  python run_live.py")


if __name__ == "__main__":
    main()
