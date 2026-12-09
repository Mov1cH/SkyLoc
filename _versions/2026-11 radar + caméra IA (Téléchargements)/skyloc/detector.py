"""Detecteur IA (YOLO) : analyse plein champ + zoom sur les zones signalees par le radar."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from ultralytics import YOLO


@dataclass
class Detection:
    cls: str
    conf: float
    x1: float
    y1: float
    x2: float
    y2: float
    from_roi: bool = False

    @property
    def center(self) -> tuple[float, float]:
        return (self.x1 + self.x2) / 2, (self.y1 + self.y2) / 2


class SkyDetector:
    def __init__(self, weights: str, classes: list[str], imgsz: int = 960, conf: float = 0.25, device=0):
        self.model = YOLO(weights)
        self.classes = classes
        self.imgsz, self.conf, self.device = imgsz, conf, device
        names = [self.model.names[i] for i in sorted(self.model.names)]
        if names != classes:
            print(f"[!] Classes du modele {names} != config {classes} - on utilise celles du modele")
            self.classes = names

    def _to_dets(self, result, ox: int = 0, oy: int = 0, scale: float = 1.0, from_roi=False) -> list[Detection]:
        out = []
        b = result.boxes
        if b is None or len(b) == 0:
            return out
        xyxy = b.xyxy.cpu().numpy()
        confs = b.conf.cpu().numpy()
        clss = b.cls.cpu().numpy().astype(int)
        for (x1, y1, x2, y2), c, k in zip(xyxy, confs, clss):
            out.append(Detection(self.classes[k], float(c),
                                 ox + x1 / scale, oy + y1 / scale, ox + x2 / scale, oy + y2 / scale, from_roi))
        return out

    def detect(self, frame: np.ndarray, rois: list[tuple[int, int]] | None = None, roi_size: int = 320) -> list[Detection]:
        """Detection plein champ + detections dans des recadrages centres sur les pistes radar.

        Le recadrage agrandit la zone ou le radar voit quelque chose : un drone de
        10 pixels dans l'image entiere devient ~20 pixels dans le crop -> l'IA le
        reconnait beaucoup mieux. C'est le radar qui "guide le regard" de la camera.
        """
        h, w = frame.shape[:2]
        dets = self._to_dets(self.model.predict(frame, imgsz=self.imgsz, conf=self.conf,
                                                device=self.device, verbose=False)[0])
        if rois:
            crops, offsets = [], []
            half = roi_size // 2
            for (cx, cy) in rois:
                x0 = int(np.clip(cx - half, 0, max(0, w - roi_size)))
                y0 = int(np.clip(cy - half, 0, max(0, h - roi_size)))
                crop = frame[y0:y0 + roi_size, x0:x0 + roi_size]
                if crop.size:
                    crops.append(crop)
                    offsets.append((x0, y0))
            if crops:
                results = self.model.predict(crops, imgsz=640, conf=self.conf, device=self.device, verbose=False)
                for r, (x0, y0) in zip(results, offsets):
                    # ultralytics renvoie les boites dans le repere du crop original -> scale = 1
                    dets += self._to_dets(r, x0, y0, 1.0, from_roi=True)
        return _nms(dets, iou_thr=0.5)


def _iou(a: Detection, b: Detection) -> float:
    ix1, iy1, ix2, iy2 = max(a.x1, b.x1), max(a.y1, b.y1), min(a.x2, b.x2), min(a.y2, b.y2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    ua = (a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - inter
    return inter / ua if ua > 0 else 0.0


def _nms(dets: list[Detection], iou_thr: float) -> list[Detection]:
    """Supprime les doublons plein-champ / crop (on garde la plus confiante)."""
    keep: list[Detection] = []
    for d in sorted(dets, key=lambda d: d.conf, reverse=True):
        if all(_iou(d, k) < iou_thr for k in keep):
            keep.append(d)
    # un gros objet coupe par le bord du zoom donne une boite partielle incluse dans la boite plein champ
    full = [k for k in keep if not k.from_roi]
    return [k for k in keep if not (k.from_roi and any(_inside(k, f) > 0.7 for f in full))]


def _inside(a: Detection, b: Detection) -> float:
    """Part de la boite a contenue dans la boite b."""
    ix1, iy1, ix2, iy2 = max(a.x1, b.x1), max(a.y1, b.y1), min(a.x2, b.x2), min(a.y2, b.y2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area = (a.x2 - a.x1) * (a.y2 - a.y1)
    return inter / area if area > 0 else 0.0
