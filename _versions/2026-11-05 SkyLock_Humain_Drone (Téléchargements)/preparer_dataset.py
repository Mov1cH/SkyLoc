"""
Convertit un dataset d'images + annotations Pascal VOC (.xml) au format YOLO, puis le sépare
en entraînement et validation.

    py preparer_dataset.py <dossier_images> <dossier_xml> [--sortie dataset_yolo] [--val 0.2]

Exemple :
    py preparer_dataset.py Drone_TrainSet_100Snippet Drone_TrainSet_XMLs_100Snippet

Ajouter d'autres sources (tes vidéos, des oiseaux...) : relance le script avec --ajouter,
les images sont fusionnées dans le même dossier de sortie.

Les images sans objet sont gardées : leur fichier .txt vide apprend à YOLO ce qui n'est PAS un drone.
"""
import argparse
import glob
import os
import random
import shutil
import xml.etree.ElementTree as ET

IMG_EXT = (".jpg", ".jpeg", ".png")


def voc_to_yolo(xml_path, classes):
    root = ET.parse(xml_path).getroot()
    w = float(root.findtext("size/width"))
    h = float(root.findtext("size/height"))
    lines = []
    for obj in root.findall("object"):
        name = obj.findtext("name").strip().lower()
        if name not in classes:
            classes.append(name)
        box = obj.find("bndbox")
        x1, y1, x2, y2 = (float(box.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax"))
        x1, x2 = max(0.0, x1), min(w, x2)
        y1, y2 = max(0.0, y1), min(h, y2)
        if x2 <= x1 or y2 <= y1:
            continue
        lines.append(f"{classes.index(name)} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} "
                     f"{(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")
    return lines


def read_classes(out):
    path = os.path.join(out, "classes.txt")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            return [l.strip() for l in fh if l.strip()]
    return []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("images")
    ap.add_argument("xml")
    ap.add_argument("--sortie", default="dataset_yolo")
    ap.add_argument("--val", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ajouter", action="store_true", help="fusionner avec un dataset déjà préparé")
    args = ap.parse_args()

    if os.path.exists(args.sortie) and not args.ajouter:
        shutil.rmtree(args.sortie)
    for split in ("train", "val"):
        os.makedirs(os.path.join(args.sortie, "images", split), exist_ok=True)
        os.makedirs(os.path.join(args.sortie, "labels", split), exist_ok=True)

    classes = read_classes(args.sortie)
    images = sorted(p for p in glob.glob(os.path.join(args.images, "*")) if p.lower().endswith(IMG_EXT))
    random.Random(args.seed).shuffle(images)
    n_val = max(1, round(len(images) * args.val))
    counts = {"train": 0, "val": 0, "sans_objet": 0, "sans_xml": 0}
    for i, img in enumerate(images):
        split = "val" if i < n_val else "train"
        base = os.path.splitext(os.path.basename(img))[0]
        xml_path = os.path.join(args.xml, base + ".xml")
        if not os.path.exists(xml_path):
            counts["sans_xml"] += 1
            continue
        lines = voc_to_yolo(xml_path, classes)
        counts["sans_objet"] += 0 if lines else 1
        shutil.copy2(img, os.path.join(args.sortie, "images", split, os.path.basename(img)))
        with open(os.path.join(args.sortie, "labels", split, base + ".txt"), "w", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + ("\n" if lines else ""))
        counts[split] += 1

    with open(os.path.join(args.sortie, "classes.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(classes) + "\n")
    with open(os.path.join(args.sortie, "data.yaml"), "w", encoding="utf-8") as fh:
        fh.write(f"path: {os.path.abspath(args.sortie).replace(os.sep, '/')}\ntrain: images/train\nval: images/val\nnames:\n")
        for i, name in enumerate(classes):
            fh.write(f"  {i}: {name}\n")
    print(f"Classes : {classes}")
    print(f"Entraînement : {counts['train']} images, validation : {counts['val']} images")
    print(f"Sans objet : {counts['sans_objet']}, sans .xml (ignorées) : {counts['sans_xml']}")
    print(f"Fichier pour YOLO : {os.path.join(args.sortie, 'data.yaml')}")


if __name__ == "__main__":
    main()
