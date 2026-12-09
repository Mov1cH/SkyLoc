"""Notifications : son, capture d'ecran, journal CSV des alertes."""
from __future__ import annotations

import csv
import sys
import threading
import time
from pathlib import Path

import cv2


class AlertManager:
    def __init__(self, log_dir: str | Path, sound: bool = True, snapshots: bool = True):
        self.dir = Path(log_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.sound, self.snapshots = sound, snapshots
        self.csv_path = self.dir / "alertes.csv"
        if not self.csv_path.exists():
            with open(self.csv_path, "w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(["horodatage", "type", "piste", "distance_m", "azimut_deg",
                                        "elevation_deg", "conf_ia", "capture"])
        self._active: set = set()

    def update(self, key, kind: str, frame, track=None, conf: float = 0.0):
        """Declenche une alerte une seule fois par evenement (cle) tant qu'il reste actif."""
        if key in self._active:
            return
        self._active.add(key)
        ts = time.strftime("%Y-%m-%d_%H-%M-%S")
        snap = ""
        if self.snapshots:
            snap = str(self.dir / f"{ts}_{kind}_{key}.jpg")
            cv2.imwrite(snap, frame)
        with open(self.csv_path, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([ts, kind, getattr(track, "id", ""), getattr(track, "range_m", ""),
                                    getattr(track, "azimuth_deg", ""), getattr(track, "elevation_deg", ""),
                                    f"{conf:.2f}", snap])
        print(f"[ALERTE] {ts} {kind} piste={getattr(track, 'id', '-')} conf={conf:.2f}")
        if self.sound:
            threading.Thread(target=_beep, args=(kind,), daemon=True).start()

    def keep_only(self, active_keys: set):
        """Oublie les alertes terminees pour pouvoir re-alerter plus tard."""
        self._active &= active_keys


def _beep(kind: str):
    if sys.platform == "win32":
        import winsound
        pattern = [(1800, 180), (1200, 180)] * 3 if kind == "DRONE" else [(1000, 250)]
        for freq, dur in pattern:
            winsound.Beep(freq, dur)
    else:
        print("\a", end="", flush=True)
