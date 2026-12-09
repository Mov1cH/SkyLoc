"""Fusion radar + camera.

Principe (le radar reste le capteur principal) :
  1. Le radar detecte et suit une cible -> piste (id, azimut, elevation, distance).
  2. On projette la piste dans l'image camera.
  3. L'IA cherche un objet pres de ce point, image apres image.
  4. Sur une fenetre glissante de N images, on vote :
       - assez d'images "drone"            -> DRONE CONFIRME  (alerte)
       - assez d'images oiseau/avion/helico -> PAS UN DRONE    (fausse alarme radar levee)
       - sinon                               -> EN VERIFICATION
  5. Une detection "drone" camera sans piste radar donne une alerte de niveau
     inferieur (CAMERA SEULE), puisque le radar ne l'a pas confirmee.
"""
from __future__ import annotations

import math
from collections import Counter, deque
from dataclasses import dataclass, field
from enum import Enum

from .detector import Detection
from .geometry import CameraGeometry
from .radar import RadarTrack


class Verdict(str, Enum):
    OUT_OF_VIEW = "HORS CHAMP CAMERA"
    PENDING = "EN VERIFICATION"
    DRONE = "DRONE CONFIRME"
    NOT_DRONE = "PAS UN DRONE"


@dataclass
class TrackState:
    track: RadarTrack
    pixel: tuple[int, int] | None = None
    history: deque = field(default_factory=lambda: deque(maxlen=10))
    verdict: Verdict = Verdict.PENDING
    label: str = ""                    # classe majoritaire vue par la camera
    matched: Detection | None = None
    best_drone_conf: float = 0.0


class Fusion:
    def __init__(self, geom: CameraGeometry, cfg: dict):
        self.geom = geom
        self.drone_conf = cfg["drone_conf"]
        self.window = cfg["window"]
        self.hits = cfg["confirm_hits"]
        self.match_px = cfg["roi_match_px"]
        self.camera_only_enabled = cfg["camera_only_alert"]
        self.states: dict[int, TrackState] = {}
        self.cam_only_hist: deque = deque(maxlen=self.window)
        self.camera_only_alert = False

    def project_tracks(self, tracks: list[RadarTrack], w: int, h: int) -> list[TrackState]:
        """Etape 1 : met a jour les pistes et calcule leur position dans l'image."""
        alive = {t.id for t in tracks}
        for tid in list(self.states):
            if tid not in alive:
                del self.states[tid]
        for t in tracks:
            st = self.states.get(t.id)
            if st is None:
                st = self.states[t.id] = TrackState(t, history=deque(maxlen=self.window))
            st.track = t
            st.pixel = self.geom.project(t.azimuth_deg, t.elevation_deg, w, h)
        return list(self.states.values())

    def update(self, dets: list[Detection]) -> list[TrackState]:
        """Etape 2 : associe les detections IA aux pistes et vote."""
        used: set[int] = set()
        for st in self.states.values():
            st.matched = None
            if st.pixel is None:
                st.verdict = Verdict.OUT_OF_VIEW
                st.history.clear()
                continue
            # detection la plus proche du point radar projete
            best, best_d = None, self.match_px
            for i, d in enumerate(dets):
                cx, cy = d.center
                dist = math.hypot(cx - st.pixel[0], cy - st.pixel[1])
                if dist < best_d:
                    best, best_d = i, dist
            if best is None:
                st.history.append("none")
            else:
                d = dets[best]
                used.add(best)
                st.matched = d
                if d.cls == "drone" and d.conf < self.drone_conf:
                    st.history.append("none")      # trop incertain pour voter "drone"
                else:
                    st.history.append(d.cls)
                if d.cls == "drone":
                    st.best_drone_conf = max(st.best_drone_conf, d.conf)
            st.verdict, st.label = self._vote(st.history)

        # detections "drone" que le radar n'a pas (encore) vues
        cam_only = any(d.cls == "drone" and d.conf >= self.drone_conf
                       for i, d in enumerate(dets) if i not in used)
        self.cam_only_hist.append(cam_only)
        self.camera_only_alert = self.camera_only_enabled and sum(self.cam_only_hist) >= self.hits
        return list(self.states.values())

    def _vote(self, hist: deque) -> tuple[Verdict, str]:
        c = Counter(h for h in hist if h != "none")
        if c.get("drone", 0) >= self.hits:
            return Verdict.DRONE, "drone"
        others = {k: v for k, v in c.items() if k != "drone"}
        if others:
            k, v = max(others.items(), key=lambda kv: kv[1])
            if v >= self.hits and v > c.get("drone", 0):
                return Verdict.NOT_DRONE, k
        return Verdict.PENDING, (c.most_common(1)[0][0] if c else "")
