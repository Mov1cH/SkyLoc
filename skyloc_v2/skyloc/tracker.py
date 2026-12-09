"""Suivi multi-cibles : filtre de Kalman etendu + association par algorithme hongrois.

Etat [x, y, vx, vy] (vitesse constante + acceleration aleatoire).
Mesure en POLAIRE [distance, angle, vitesse radiale] : c'est ce que le radar mesure
vraiment, avec des precisions tres differentes (distance ~cm, angle ~10-15 deg).
L'altitude est lissee a part (le suivi se fait dans le plan).
"""
from collections import deque

import numpy as np
from scipy.optimize import linear_sum_assignment

FRAME_PERIOD = 0.05


def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


class Track:
    _next = 1

    def __init__(self, c, prof):
        self.id = Track._next
        Track._next += 1
        r = max(c['r'], 0.3)
        self.s = np.array([c['x'], c['y'], c['vr'] * c['x'] / r, c['vr'] * c['y'] / r])
        lat = max(r * prof.sigma_az, prof.body)
        self.P = np.diag([lat ** 2, lat ** 2, 1.0, 1.0])
        self.hits, self.age, self.missed = 1, 1, 0
        self.confirmed = False
        self.alt, self.spread, self.snr = c['alt'], c['spread'], c['snr']
        self.last_speed = abs(c['vr'])
        self.close = 0
        self.trail = deque([(c['x'], c['y'])], maxlen=60)

    # ---------------- modele ----------------
    def predict(self, dt, q):
        F = np.eye(4)
        F[0, 2] = F[1, 3] = dt
        G = np.array([[dt * dt / 2, 0], [0, dt * dt / 2], [dt, 0], [0, dt]])
        self.s = F @ self.s
        self.P = F @ self.P @ F.T + q * q * (G @ G.T)
        self.age += 1

    def h(self):
        x, y, vx, vy = self.s
        r = max(np.hypot(x, y), 0.3)
        cross = vx * y - x * vy
        z = np.array([r, np.arctan2(x, y), (x * vx + y * vy) / r])
        H = np.array([[x / r, y / r, 0, 0],
                      [y / r ** 2, -x / r ** 2, 0, 0],
                      [y * cross / r ** 3, -x * cross / r ** 3, x / r, y / r]])
        return z, H

    def innovation(self, c, prof):
        z_pred, H = self.h()
        r = max(c['r'], 0.3)
        R = np.diag([prof.sigma_range ** 2 + prof.body ** 2,
                     prof.sigma_az ** 2 + (prof.body / r) ** 2,
                     prof.sigma_vr ** 2])
        y = np.array([c['r'], c['az'], c['vr']]) - z_pred
        y[1] = _wrap(y[1])
        S = H @ self.P @ H.T + R
        return float(y @ np.linalg.solve(S, y)), (y, H, R, S)

    def update(self, inn, c, prof):
        y, H, R, S = inn
        K = self.P @ H.T @ np.linalg.inv(S)
        self.s = self.s + K @ y
        A = np.eye(4) - K @ H
        self.P = A @ self.P @ A.T + K @ R @ K.T                     # forme de Joseph
        sp = np.hypot(self.s[2], self.s[3])
        if sp > prof.max_speed:
            self.s[2:] *= prof.max_speed / sp
        self.hits += 1
        self.missed = 0
        self.confirmed |= self.hits >= prof.confirm_hits
        self.last_speed = float(np.hypot(self.s[2], self.s[3]))
        self.alt += 0.3 * (c['alt'] - self.alt)
        self.spread = max(c['spread'], 0.9 * self.spread)
        self.snr = c['snr']
        self.trail.append((self.s[0], self.s[1]))

    def coast(self, prof):
        self.missed += 1
        self.s[2:] *= prof.vel_decay
        self.trail.append((self.s[0], self.s[1]))

    # ---------------- infos ----------------
    @property
    def pos(self):
        return float(self.s[0]), float(self.s[1])

    @property
    def vel(self):
        return float(self.s[2]), float(self.s[3])

    @property
    def range(self):
        return float(np.hypot(self.s[0], self.s[1]))

    @property
    def azimuth_deg(self):
        return float(np.degrees(np.arctan2(self.s[0], self.s[1])))

    def sigma_radial_lateral(self):
        th = np.arctan2(self.s[0], self.s[1])
        ur = np.array([np.sin(th), np.cos(th)])
        ul = np.array([np.cos(th), -np.sin(th)])
        P = self.P[:2, :2]
        return float(np.sqrt(max(ur @ P @ ur, 0))), float(np.sqrt(max(ul @ P @ ul, 0)))

    def vr_pred(self):
        r = max(self.range, 0.3)
        return float((self.s[0] * self.s[2] + self.s[1] * self.s[3]) / r)


class Tracker:
    def __init__(self, prof):
        self.p = prof
        self.tracks = []
        self.last_frame = None
        self.assoc = {}            # index amas -> id piste (derniere trame)

    def _dt(self, frame):
        if self.last_frame is None or frame <= self.last_frame:
            dt = FRAME_PERIOD
        else:
            dt = min(20, frame - self.last_frame) * FRAME_PERIOD
        self.last_frame = frame
        return dt

    def _allowed(self, t, c):
        """Regles physiques AVANT le test statistique (chacune vient d'un essai reel)."""
        p = self.p
        d = np.hypot(c['x'] - t.s[0], c['y'] - t.s[1])
        if not t.confirmed and c['n'] < p.birth_min_pts:
            return False                                 # un point isole ne confirme rien
        if c['n'] == 1 and t.confirmed and d > max(p.single_pt_max_dist,
                                                    p.single_pt_k * c['r'] * p.sigma_az):
            return False                                 # point isole loin : echo sur un mur
        if c['v_abs'] < p.birth_min_v:                   # amas immobile :
            if abs(t.vr_pred()) >= p.lateral_vr or d > p.static_assoc_dist:
                return False                             # ...seulement si on va "de cote"
        return True

    def step(self, clusters, frame):
        p = self.p
        dt = self._dt(frame)
        for t in self.tracks:
            t.predict(dt, p.sigma_accel)

        # association
        self.assoc = {}
        used_t, used_c = set(), set()
        if self.tracks and clusters:
            cost = np.full((len(self.tracks), len(clusters)), 1e6)
            cache = {}
            for i, t in enumerate(self.tracks):
                for j, c in enumerate(clusters):
                    if not self._allowed(t, c):
                        continue
                    d2, inn = t.innovation(c, p)
                    if d2 < p.gate_chi2:
                        cost[i, j], cache[i, j] = d2, inn
            for i, j in zip(*linear_sum_assignment(cost)):
                if cost[i, j] < p.gate_chi2:
                    self.tracks[i].update(cache[i, j], clusters[j], p)
                    used_t.add(i)
                    used_c.add(j)
                    self.assoc[j] = self.tracks[i].id
        for i, t in enumerate(self.tracks):
            if i not in used_t:
                t.coast(p)

        # naissance : un amas qui bouge, loin des pistes existantes
        for j, c in enumerate(clusters):
            if (j in used_c or c['n'] < p.birth_min_pts or c['v_abs'] < p.birth_min_v
                    or len(self.tracks) >= p.max_tracks):
                continue
            if any(np.hypot(t.s[0] - c['x'], t.s[1] - c['y']) < p.birth_exclusion
                   for t in self.tracks):
                continue
            if c['snr'] < p.birth_min_snr:
                continue                                 # pas assez au-dessus du bruit
            if self._shadowed(c['r'], c['vr']):
                continue                                 # echo multi-trajet d'une vraie piste
            self.tracks.append(Track(c, p))
            self.assoc[j] = self.tracks[-1].id

        self._merge()
        self._ghosts()
        self._prune(dt)
        return self.tracks

    def _shadowed(self, r, vr, exclude=None):
        """Vrai si (r, vr) ressemble a l'echo multi-trajet d'une piste confirmee plus ancienne :
        un peu plus loin (chemin plus long), meme vitesse radiale, angle quelconque.
        C'est toujours la piste la PLUS LOIN qui est l'echo, meme si elle est plus ancienne.
        Limite : deux personnes cote a cote, a la meme distance et au meme pas -> une seule."""
        lo, hi = self.p.ghost_dr
        lo = max(lo, 0.05) if exclude is not None else lo   # entre pistes : strictement plus loin
        return any(t is not exclude and t.confirmed and lo < r - t.range < hi and
                   abs(vr - t.vr_pred()) < self.p.ghost_dv
                   for t in self.tracks)

    def _ghosts(self):
        drop = set()
        for t in self.tracks:
            if t.confirmed and self._shadowed(t.range, t.vr_pred(), exclude=t):
                t.shadow = getattr(t, 'shadow', 0) + 1
                if t.shadow >= self.p.ghost_frames:
                    drop.add(t.id)
            else:
                t.shadow = 0
        self.tracks = [t for t in self.tracks if t.id not in drop]

    def _merge(self):
        """Deux pistes confirmees collees, a la meme vitesse, pendant 0.4 s = une seule cible."""
        drop = set()
        for i, a in enumerate(self.tracks):
            for b in self.tracks[i + 1:]:
                if (np.hypot(*(a.s[:2] - b.s[:2])) < self.p.merge_dist and
                        np.hypot(*(a.s[2:] - b.s[2:])) < 1.0):
                    a.close += 1
                    b.close += 1
                    if min(a.close, b.close) >= 8:
                        drop.add(b.id if a.hits >= b.hits else a.id)
        self.tracks = [t for t in self.tracks if t.id not in drop]

    def _prune(self, dt):
        p = self.p
        keep = []
        for t in self.tracks:
            if t.confirmed:
                hold = p.hold_still_s if t.last_speed < p.still_speed else p.lost_after_s
                ok = t.missed * FRAME_PERIOD < hold
            else:
                ok = t.missed <= p.tentative_max_miss and t.age <= 3 * p.confirm_hits
            if ok:
                keep.append(t)
        self.tracks = keep


def label(t, prof):
    """Classification simple, a recaler sur des enregistrements (evaluate.py --features)."""
    if prof.name == 'drone':
        if t.alt > prof.drone_min_alt or t.spread > prof.drone_min_spread:
            return 'DRONE'
        return 'cible'
    return prof.target
