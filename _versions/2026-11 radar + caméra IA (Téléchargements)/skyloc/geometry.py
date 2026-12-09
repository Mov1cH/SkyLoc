"""Projection d'une piste radar (azimut / elevation) dans l'image camera.

Modele simple "camera pinhole" : la camera est posee a cote du radar, on connait
la direction de son axe optique (azimut, elevation) et son champ de vision.
Suffisant tant que la cible est loin devant l'ecart radar-camera (quelques metres).
"""
from __future__ import annotations

import math


def wrap180(a: float) -> float:
    return (a + 180.0) % 360.0 - 180.0


class CameraGeometry:
    def __init__(self, azimuth_deg: float, elevation_deg: float, hfov_deg: float, vfov_deg: float):
        self.az0, self.el0 = azimuth_deg, elevation_deg
        self.hfov, self.vfov = hfov_deg, vfov_deg

    def project(self, az_deg: float, el_deg: float, width: int, height: int) -> tuple[int, int] | None:
        """Retourne (x, y) pixel, ou None si la cible est hors du champ de la camera."""
        daz = wrap180(az_deg - self.az0)
        delv = el_deg - self.el0
        if abs(daz) > self.hfov / 2 or abs(delv) > self.vfov / 2:
            return None
        # projection perspective (tan) plutot que lineaire -> plus juste sur les bords
        fx = (width / 2) / math.tan(math.radians(self.hfov / 2))
        fy = (height / 2) / math.tan(math.radians(self.vfov / 2))
        x = width / 2 + fx * math.tan(math.radians(daz))
        y = height / 2 - fy * math.tan(math.radians(delv))
        return int(round(x)), int(round(y))
