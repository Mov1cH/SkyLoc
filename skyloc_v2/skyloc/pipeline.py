"""Traitement des points : filtrage, decor immobile appris, regroupement en amas."""
import numpy as np
from sklearn.cluster import DBSCAN


class ClutterMap:
    """Carte d'occupation des points IMMOBILES (moyenne glissante lente).
    Murs / meubles : toujours la -> appris puis masques. Personne arretee quelques
    secondes : pas assez longtemps -> reste visible. Prechauffage rapide (~2 s)."""

    def __init__(self, prof):
        self.p = prof
        self.nx = int(np.ceil((prof.roi_x[1] - prof.roi_x[0]) / prof.clutter_cell)) + 1
        self.ny = int(np.ceil((prof.roi_y[1] - prof.roi_y[0]) / prof.clutter_cell)) + 1
        self.reset()

    def reset(self):
        self.occ = np.zeros((self.nx, self.ny))
        self.n = 0

    @property
    def learning(self):
        return self.n < 40

    def _cells(self, pts):
        ix = ((pts[:, 0] - self.p.roi_x[0]) / self.p.clutter_cell).astype(int)
        iy = ((pts[:, 1] - self.p.roi_y[0]) / self.p.clutter_cell).astype(int)
        return np.clip(ix, 0, self.nx - 1), np.clip(iy, 0, self.ny - 1)

    def update(self, pts, dt):
        self.n += 1
        a = max(min(1.0, dt / self.p.clutter_tau), 1.0 / self.n)
        hit = np.zeros((self.nx, self.ny))
        st = pts[np.abs(pts[:, 3]) < self.p.static_v] if len(pts) else pts
        if len(st):
            ix, iy = self._cells(st)
            hit[ix, iy] = 1.0
            nb = np.zeros_like(hit)                       # le decor "tremble" d'une case
            nb[1:] = np.maximum(nb[1:], hit[:-1]); nb[:-1] = np.maximum(nb[:-1], hit[1:])
            nb[:, 1:] = np.maximum(nb[:, 1:], hit[:, :-1]); nb[:, :-1] = np.maximum(nb[:, :-1], hit[:, 1:])
            hit = np.maximum(hit, 0.5 * nb)
        self.occ += a * (hit - self.occ)

    def mask(self, pts):
        if len(pts) == 0:
            return np.zeros(0, bool)
        ix, iy = self._cells(pts)
        return (self.occ[ix, iy] > self.p.clutter_thr) & (np.abs(pts[:, 3]) < self.p.static_v)


def filter_points(pts, prof):
    """Masque des points plausibles : zone, hauteur, SNR (plus exigeant pres du radar)."""
    if len(pts) == 0:
        return np.zeros(0, bool)
    x, y, z, snr = pts[:, 0], pts[:, 1], pts[:, 2], pts[:, 4]
    r = np.maximum(np.hypot(x, y), 0.3)
    thr = prof.min_snr + 20 * np.log10(np.maximum(prof.snr_near_range / r, 1.0))
    return ((x >= prof.roi_x[0]) & (x <= prof.roi_x[1]) & (y >= prof.roi_y[0]) &
            (y <= prof.roi_y[1]) & (z >= prof.z_range[0]) & (z <= prof.z_range[1]) & (snr >= thr))


def cluster(pts, prof):
    """Amas de points (DBSCAN sur x, y et vitesse Doppler). Chaque amas :
    r, az, vr (moyennes ponderees SNR), x, y, alt, n, v_abs (|v| moyen), spread."""
    if len(pts) == 0:
        return []
    feat = np.column_stack([pts[:, 0], pts[:, 1], prof.cluster_v_scale * pts[:, 3]])
    labels = DBSCAN(eps=prof.cluster_eps, min_samples=1).fit_predict(feat)
    out = []
    for lb in np.unique(labels):
        p = pts[labels == lb]
        w = np.maximum(p[:, 4], 1e-3)
        x, y = np.average(p[:, 0], weights=w), np.average(p[:, 1], weights=w)
        out.append({
            'x': float(x), 'y': float(y), 'r': float(np.hypot(x, y)), 'az': float(np.arctan2(x, y)),
            'vr': float(np.average(p[:, 3], weights=w)),
            'alt': float(np.average(p[:, 2], weights=w)),
            'n': len(p), 'snr': float(p[:, 4].max()),
            'v_abs': float(np.sqrt(np.average(p[:, 3] ** 2, weights=w))),
            'spread': float(np.ptp(p[:, 3])) if len(p) > 1 else 0.0,
        })
    return out


class Frontend:
    """Enchaine : filtrage -> apprentissage du decor -> masquage -> regroupement."""

    def __init__(self, prof):
        self.p = prof
        self.clutter = ClutterMap(prof)
        self.kept = np.zeros(0, bool)
        self.is_clutter = np.zeros(0, bool)

    def process(self, pts, dt):
        m = filter_points(pts, self.p)
        if len(pts):
            self.clutter.update(pts[m], dt)
            c = self.clutter.mask(pts)
            m &= ~c
        else:
            c = np.zeros(0, bool)
        self.kept, self.is_clutter = m, c
        return cluster(pts[m], self.p) if len(pts) else []
