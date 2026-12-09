"""Affichage OpenCV : boites IA, pistes radar, bandeau d'alerte."""
from __future__ import annotations

import time

import cv2
import numpy as np

from .detector import Detection
from .fusion import TrackState, Verdict

# BGR
COLORS = {
    "drone": (0, 0, 255),
    "bird": (0, 200, 0),
    "airplane": (255, 160, 0),
    "helicopter": (0, 200, 255),
}
FR = {"drone": "drone", "bird": "oiseau", "airplane": "avion", "helicopter": "helico", "": "?"}
VERDICT_COLORS = {
    Verdict.DRONE: (0, 0, 255),
    Verdict.NOT_DRONE: (0, 180, 0),
    Verdict.PENDING: (0, 200, 255),
    Verdict.OUT_OF_VIEW: (160, 160, 160),
}
FONT = cv2.FONT_HERSHEY_SIMPLEX


def _text(img, txt, org, scale=0.6, color=(255, 255, 255), thick=1, bg=None):
    (tw, th), base = cv2.getTextSize(txt, FONT, scale, thick)
    x, y = org
    if bg is not None:
        cv2.rectangle(img, (x - 3, y - th - 4), (x + tw + 3, y + base), bg, -1)
    cv2.putText(img, txt, (x, y), FONT, scale, color, thick, cv2.LINE_AA)


def draw(frame: np.ndarray, dets: list[Detection], states: list[TrackState],
         camera_only: bool, fps: float, radar_on: bool) -> np.ndarray:
    img = frame.copy()
    h, w = img.shape[:2]

    # 1) detections IA
    for d in dets:
        c = COLORS.get(d.cls, (255, 255, 255))
        cv2.rectangle(img, (int(d.x1), int(d.y1)), (int(d.x2), int(d.y2)), c, 2)
        tag = f"{FR.get(d.cls, d.cls)} {d.conf:.2f}" + (" [zoom]" if d.from_roi else "")
        _text(img, tag, (int(d.x1), max(15, int(d.y1) - 5)), 0.5, (255, 255, 255), 1, c)

    # 2) pistes radar projetees
    for st in states:
        if st.pixel is None:
            continue
        x, y = st.pixel
        c = VERDICT_COLORS[st.verdict]
        cv2.drawMarker(img, (x, y), c, cv2.MARKER_TILTED_CROSS, 22, 2)
        cv2.circle(img, (x, y), 40, c, 1)
        _text(img, f"R#{st.track.id}", (x + 44, y), 0.5, c, 1)

    # 3) panneau des pistes (a droite)
    panel_w = 300
    overlay = img.copy()
    cv2.rectangle(overlay, (w - panel_w, 0), (w, 30 + 26 * max(1, len(states)) + 10), (30, 30, 30), -1)
    img = cv2.addWeighted(overlay, 0.6, img, 0.4, 0)
    _text(img, "PISTES RADAR" if radar_on else "RADAR: non connecte", (w - panel_w + 8, 22), 0.55, (255, 255, 255), 1)
    for i, st in enumerate(sorted(states, key=lambda s: s.track.id)):
        rng = f"{st.track.range_m:.0f}m" if st.track.range_m is not None else "--"
        lbl = f" ({FR.get(st.label, st.label)})" if st.verdict == Verdict.NOT_DRONE else ""
        _text(img, f"#{st.track.id} {rng}  {st.verdict.value}{lbl}",
              (w - panel_w + 8, 48 + 26 * i), 0.5, VERDICT_COLORS[st.verdict], 2)

    # 4) bandeau d'alerte
    confirmed = [s for s in states if s.verdict == Verdict.DRONE]
    blink = int(time.time() * 3) % 2 == 0
    if confirmed:
        ids = ", ".join(f"#{s.track.id}" + (f" {s.track.range_m:.0f}m" if s.track.range_m else "") for s in confirmed)
        bg = (0, 0, 255) if blink else (0, 0, 160)
        cv2.rectangle(img, (0, h - 70), (w, h), bg, -1)
        _text(img, f"ALERTE DRONE CONFIRME (radar + IA) - piste {ids}", (15, h - 28), 0.9, (255, 255, 255), 2)
    elif camera_only:
        cv2.rectangle(img, (0, h - 50), (w, h), (0, 140, 255), -1)
        _text(img, "Drone vu par la camera - non confirme par le radar", (15, h - 18), 0.7, (0, 0, 0), 2)

    # cadre rouge clignotant
    if confirmed and blink:
        cv2.rectangle(img, (0, 0), (w - 1, h - 1), (0, 0, 255), 8)

    _text(img, f"{fps:.1f} FPS", (10, 25), 0.6, (255, 255, 255), 1, (0, 0, 0))
    return img
