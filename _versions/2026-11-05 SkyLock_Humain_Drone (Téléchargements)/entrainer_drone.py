"""
Entraîne YOLO à reconnaître les drones, à partir du modèle standard (transfert d'apprentissage).

    py entrainer_drone.py --data dataset_yolo/data.yaml

Sur un PC avec carte NVIDIA, la carte est utilisée automatiquement. Résultat : best.pt, copié
à côté de ce script. L'IHM le propose alors en premier dans le champ Modèle.
"""
import argparse
import os
import shutil

from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="dataset_yolo/data.yaml")
    ap.add_argument("--modele", default="yolo26n.pt", help="yolo26n.pt (rapide) ou yolo26s.pt (plus précis, plus lent)")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--nom", default="drone")
    args = ap.parse_args()

    model = YOLO(args.modele)
    model.train(
        data=args.data, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch, workers=args.workers,
        project="runs", name=args.nom, exist_ok=True,
        patience=30,        # arrêt si plus de progrès
        freeze=10,          # petit dataset : on ne réapprend que la tête du réseau
        mosaic=1.0,         # assemble 4 images : rend les drones plus petits à l'entraînement
        scale=0.7,          # grossit ou rétrécit le drone
        close_mosaic=15,
        fliplr=0.5, flipud=0.0,
        hsv_v=0.5,          # variations de lumière du ciel
    )
    src = os.path.join(str(model.trainer.save_dir), "weights", "best.pt")
    dst = os.path.join(os.path.dirname(os.path.abspath(__file__)), "best.pt")
    shutil.copy2(src, dst)

    metrics = YOLO(dst).val(data=args.data, imgsz=args.imgsz, verbose=False)
    print(f"\nModèle prêt : {dst}")
    print(f"Sur la validation : précision {metrics.box.mp:.2f}, rappel {metrics.box.mr:.2f}, mAP50 {metrics.box.map50:.2f}")


if __name__ == "__main__":
    main()
