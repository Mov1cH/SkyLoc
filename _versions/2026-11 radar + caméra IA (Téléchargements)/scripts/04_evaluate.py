"""Etape 4 : evaluation du modele sur le jeu de test + metriques "drone ou pas".

    python scripts/04_evaluate.py
    python scripts/04_evaluate.py --weights runs/skyloc/train/weights/best.pt --split test

Affiche :
  - mAP50 / mAP50-95 par classe (metriques standard de detection)
  - une matrice de confusion (dans runs/skyloc/eval/)
  - les metriques de la question binaire qui nous interesse : "est-ce un drone ?"
    (precision = quand l'IA dit drone, a-t-elle raison ; rappel = quelle part des drones est trouvee)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import yaml  # noqa: E402
from ultralytics import YOLO  # noqa: E402

from skyloc import ROOT  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=str(ROOT / "runs/skyloc/train/weights/best.pt"))
    ap.add_argument("--data", default=str(ROOT / "data/skyloc/dataset.yaml"))
    ap.add_argument("--split", default="test")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.45, help="seuil 'drone' utilise par l'appli")
    args = ap.parse_args()

    model = YOLO(args.weights)
    m = model.val(data=args.data, split=args.split, imgsz=args.imgsz,
                  project=str(ROOT / "runs/skyloc"), name="eval", exist_ok=True, plots=True)
    print("\n=== mAP par classe ===")
    for i, name in model.names.items():
        try:
            p, r, ap50, ap = m.box.class_result(list(m.box.ap_class_index).index(i))
            print(f"{name:12s} P={p:.3f} R={r:.3f} mAP50={ap50:.3f} mAP50-95={ap:.3f}")
        except ValueError:
            print(f"{name:12s} (absente du split {args.split})")
    print(f"{'GLOBAL':12s} mAP50={m.box.map50:.3f} mAP50-95={m.box.map:.3f}")

    # --- question binaire image par image : y a-t-il un drone ? ---
    with open(args.data, encoding="utf-8") as f:
        d = yaml.safe_load(f)
    root = Path(d["path"])
    img_dir = root / d[args.split]
    drone_id = [k for k, v in model.names.items() if v == "drone"][0]
    imgs = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    tp = fp = fn = tn = 0
    for i in range(0, len(imgs), 32):
        batch = imgs[i:i + 32]
        res = model.predict([str(p) for p in batch], imgsz=args.imgsz, conf=args.conf, verbose=False)
        for p, r in zip(batch, res):
            lbl = root / "labels" / args.split / (p.stem + ".txt")
            truth = lbl.exists() and any(l.split()[0] == str(drone_id) for l in lbl.read_text().splitlines() if l.strip())
            pred = any(int(c) == drone_id for c in r.boxes.cls.tolist())
            tp += truth and pred
            fp += (not truth) and pred
            fn += truth and not pred
            tn += (not truth) and not pred
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    print(f"\n=== 'Drone ou pas ?' par image (seuil {args.conf}) sur {len(imgs)} images ===")
    print(f"Vrais positifs {tp} | Faux positifs {fp} | Faux negatifs {fn} | Vrais negatifs {tn}")
    print(f"Precision {prec:.3f} | Rappel {rec:.3f} | F1 {2 * prec * rec / max(prec + rec, 1e-9):.3f}")
    print(f"Taux de fausse alarme (oiseau/avion/helico/ciel pris pour drone) : {fp / max(fp + tn, 1):.3f}")
    print(f"\nGraphiques (matrice de confusion, courbes PR) : {ROOT / 'runs/skyloc/eval'}")


if __name__ == "__main__":
    main()
