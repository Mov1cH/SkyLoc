"""Couplage radar SkyLoc v2 <-> camera + YOLO (IHM de SkyLock_Humain_Drone).

Aucune dependance a Qt ici : tout se teste sans ecran (tests/test_fusion.py).
L'interface qui s'en sert est ihm_fusion.py.

Conventions
- Les points radar sont remis dans le repere REEL des leur arrivee : x > 0 = a droite,
  y = devant le radar, z = hauteur. Le signe de x vient de l'installation (x_sign = -1 par
  defaut, comme `run.py live` : installation du 05/11).
- La camera est supposee au meme endroit que le radar et orientee pareil (projection
  approchee, en attendant une vraie calibration radar-camera).
"""
import math
import os

import numpy as np

from . import pipeline, profiles, sim
from . import tracker as trk

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # dossier skyloc_v2

# classe YOLO a associer aux pistes, selon le profil radar
YOLO_CLASS = {'humain': 'person', 'drone': 'drone'}
TARGET_SIZE = {'person': 1.7, 'drone': 0.35}   # m : hauteur d'une personne, envergure d'un drone


# ---------------------------------------------------------------- configuration radar
def profile_cfg_path(name):
    """configs/<profil>.cfg genere par `python run.py cfg <profil>` (None s'il n'existe pas)."""
    p = os.path.join(HERE, 'configs', f'{name}.cfg')
    return p if os.path.isfile(p) else None


def frame_period_from_cfg(lines):
    """Periode de trame (s) lue dans frameCfg (6e champ, en ms). None si absente."""
    for line in lines:
        parts = line.split()
        if parts and parts[0] == 'frameCfg' and len(parts) >= 6:
            try:
                return float(parts[5]) / 1000.0
            except ValueError:
                return None
    return None


def to_skyloc_points(points, snr, x_sign=-1.0):
    """(N,4) x,y,z,v + SNR (N,) en dB -> (N,5) x,y,z,v,snr dans le repere reel."""
    pts = np.asarray(points, float).reshape(-1, 4)
    n = len(pts)
    s = np.asarray(snr, float) if snr is not None and len(snr) == n else np.full(n, 99.0)
    out = np.column_stack([pts, s]) if n else np.zeros((0, 5))
    if n:
        out[:, 0] *= x_sign
    return out


# ---------------------------------------------------------------- suivi radar
class RadarTracking:
    """Chaine SkyLoc v2 trame par trame : filtrage -> decor appris -> amas -> Kalman.
    Exactement la meme chaine que `run.py live` (pipeline.Frontend + tracker.Tracker)."""

    def __init__(self, profile='humain', frame_period=None, **overrides):
        self.prof = profiles.get(profile, **overrides)
        if frame_period:
            trk.FRAME_PERIOD = float(frame_period)     # lu par Tracker._dt et Tracker._prune
        self.frame_period = trk.FRAME_PERIOD
        self.frontend = pipeline.Frontend(self.prof)
        self.tracker = trk.Tracker(self.prof)
        self.points = np.zeros((0, 5))
        self.clusters = []
        self.last_frame = None
        self.lost = 0

    @property
    def learning(self):
        return self.frontend.clutter.learning

    def reset_clutter(self):
        self.frontend.clutter.reset()

    def step(self, frame_num, pts5):
        """pts5 : (N,5) dans le repere reel. Renvoie les pistes confirmees."""
        fp = self.frame_period
        if self.last_frame is None or frame_num <= self.last_frame:
            dt = fp
        else:
            dt = min(20, frame_num - self.last_frame) * fp
            self.lost += max(0, frame_num - self.last_frame - 1)
        self.last_frame = frame_num
        self.points = pts5
        self.clusters = self.frontend.process(pts5, dt)
        self.tracker.step(self.clusters, frame_num)
        return self.confirmed()

    def confirmed(self):
        return [t for t in self.tracker.tracks if t.confirmed]

    def label(self, t):
        return trk.label(t, self.prof)

    @property
    def kept(self):
        return self.frontend.kept

    @property
    def is_clutter(self):
        return self.frontend.is_clutter


def ellipse(t, k=2.0, n=40):
    """Ellipse de precision (+/- k ecarts-types) d'une piste, centree sur 0."""
    vals, vecs = np.linalg.eigh(t.P[:2, :2])
    vals = np.sqrt(np.maximum(vals, 1e-6)) * k
    a = np.linspace(0, 2 * np.pi, n)
    e = vecs @ np.vstack([vals[0] * np.cos(a), vals[1] * np.sin(a)])
    return e[0], e[1]


def sim_frames(profile='humain', seed=0):
    """Trames du simulateur v2 (couloir pour humain, orbite pour drone), repere reel."""
    frames, _ = sim.simulate('couloir' if profile == 'humain' else 'drone', seed=seed)
    return frames


# ---------------------------------------------------------------- camera
def focal_px(w, hfov_deg):
    return (w / 2) / math.tan(math.radians(hfov_deg) / 2)


def project(xyz, w, h, hfov_deg):
    """Projection pinhole (repere reel). Renvoie u, v, valides (devant la camera)."""
    xyz = np.asarray(xyz, float).reshape(-1, 3)
    fx = focal_px(w, hfov_deg)
    x, y, z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    valid = y > 0.3
    ys = np.where(valid, y, 1.0)
    return w / 2 + fx * x / ys, h / 2 - fx * z / ys, valid


def match_boxes(dets, tracks, w, h, hfov_deg, yolo_class='person',
                min_margin_deg=6.0, max_margin_deg=20.0):
    """Associe chaque cadre YOLO de la classe voulue a au plus une piste radar (et inversement).

    1. L'azimut de la piste doit tomber dans le cadre, elargi de la precision laterale de la
       piste (le radar donne l'angle a 12-18 deg pres, la distance a quelques cm).
    2. La distance deduite de la taille du cadre (personne de 1,7 m) doit rester du meme ordre
       que la distance radar (facteur 2), sauf si le cadre touche le haut ou le bas de l'image.
    Les ambiguites (deux personnes proches) sont tranchees par l'algorithme hongrois.
    dets : [(classe, conf, x1, y1, x2, y2)]. Renvoie {indice du cadre: piste}.
    """
    idx = [i for i, d in enumerate(dets) if d[0] == yolo_class]
    if not tracks or not idx:
        return {}
    from scipy.optimize import linear_sum_assignment
    fx = focal_px(w, hfov_deg)
    size = TARGET_SIZE.get(yolo_class, 1.0)
    big = 1e6
    cost = np.full((len(idx), len(tracks)), big)
    for a, i in enumerate(idx):
        _, _, x1, y1, x2, y2 = dets[i]
        az1 = math.degrees(math.atan((x1 - w / 2) / fx))
        az2 = math.degrees(math.atan((x2 - w / 2) / fx))
        azc = 0.5 * (az1 + az2)
        extent = (y2 - y1) if yolo_class == 'person' else max(x2 - x1, y2 - y1)
        cut = y1 <= 2 or y2 >= h - 2
        for b, t in enumerate(tracks):
            r = max(t.range, 0.3)
            az_t = t.azimuth_deg
            _, sl = t.sigma_radial_lateral()
            margin = min(max(math.degrees(2 * sl / r), min_margin_deg), max_margin_deg)
            outside = max(az1 - az_t, 0.0, az_t - az2)
            if outside > margin:
                continue
            ratio = (fx * size / max(extent, 1.0)) / r
            if not cut and not 0.5 <= ratio <= 2.0:
                continue
            cost[a, b] = outside / margin + 0.02 * abs(az_t - azc) + 0.5 * abs(math.log(ratio))
    return {idx[a]: tracks[b] for a, b in zip(*linear_sum_assignment(cost)) if cost[a, b] < big}


def side_word(az_deg):
    return 'droite' if az_deg > 3 else 'gauche' if az_deg < -3 else 'en face'
