"""
human_tracker.py - Suivi et classification IA de personnes avec l'AWR1843BOOST

Améliorations intégrées :
  1. Filtre IA point par point (point_cleaner.joblib) pour supprimer les échos de murs
  2. Repli géométrique automatique (ROI_X = -2.5 à 2.0 m, ROI_Y = 1.2 à 3.1 m)
  3. Rejet du réflecteur de fond à 3.58 m et des rebonds latéraux
  4. DBSCAN_EPS (0.9 m), MERGE_DIST (1.2 m) et rejet des naissances statiques
  5. Inférence IA de classification de cible (human_model.joblib)

Utilisation :
  python human_tracker.py                        live
  python human_tracker.py --record               live + enregistrement session_*.pkl
  python human_tracker.py --replay session.pkl   rejoue un enregistrement
"""

import argparse
import os
import pickle
import queue
import struct
import threading
import time
from collections import deque

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import DBSCAN

# ======================= CHARGEMENT DES MODÈLES IA =======================
try:
    import joblib

    # Modèle de classification de cible (HUMAIN / DRONE / BRUIT)
    MODEL_PATH = 'human_model.joblib'
    AI_MODEL = joblib.load(MODEL_PATH) if os.path.exists(MODEL_PATH) else None
    if AI_MODEL:
        print(f"[IA] Modèle de classification '{MODEL_PATH}' actif.")
    else:
        print("[IA] Modèle de classification absent : mode suivi géométrique.")

    # Modèle de nettoyage des échos point par point
    CLEANER_PATH = 'point_cleaner.joblib'
    POINT_CLEANER = joblib.load(CLEANER_PATH) if os.path.exists(CLEANER_PATH) else None
    if POINT_CLEANER:
        print(f"[IA] Filtre anti-échos IA '{CLEANER_PATH}' actif.")
    else:
        print("[IA] Filtre anti-échos IA absent : filtrage par boîte ROI active.")

except Exception as e:
    AI_MODEL = None
    POINT_CLEANER = None
    print(f"[IA] Ingestion IA désactivée ({e})")

# ======================= LIAISON MAC =======================
CFG_PORT = '/dev/cu.usbmodemR20910491'               # Port de commande CLI
DATA_PORT = '/dev/cu.usbmodemR20910494'              # Port de données DATA
CFG_FILE = 'humain_track.cfg'
MAGIC = b'\x02\x01\x04\x03\x06\x05\x08\x07'
HEADER_LEN = 40
FRAME_PERIOD = 0.050          # 50 ms

# ======================= ZONE ET FILTRES POINTS =======================
# Calibré d'après les sessions réelles :
# - Englobe tes pas à gauche (X = -1.9 m) et coupe le mur droit (X = 2.3 m)
# - Coupe net à 3.1 m pour supprimer le réflecteur persistant à Y = 3.58 m
ROI_X = (-2.5, 2.0)
ROI_Y = (1.2, 3.1)
MIN_SNR = 13.0                # dB
VR_SIGN = 1.0

# ======================= CLUSTERING ET FUSION =======================
DBSCAN_EPS = 0.9              # m : agrège torse et membres
DBSCAN_MIN_SAMPLES = 2        # Pas de cible sur un point isolé
BIRTH_MIN_PTS = 2
BIRTH_EXCLUSION = 1.3         # m : pas de deuxième cible collée
MERGE_DIST = 1.2              # m : fusion de pistes proches
MERGE_DV = 0.8                # m/s
MERGE_FRAMES = 6
MIN_BIRTH_SPEED = 0.15        # m/s : rejet absolu des échos immobiles

# ======================= EKF =======================
SIGMA_RANGE = 0.12            # m
SIGMA_ANGLE = np.radians(6)   # rad
SIGMA_VR = 0.30               # m/s
SIGMA_BODY = 0.35             # m
SIGMA_ACCEL = 4.0             # m/s^2 : encaisse les virages brusques
VEL_DECAY = 0.90
MAX_SPEED = 4.0               # m/s

# ======================= GESTION DES PISTES =======================
GATE_CHI2 = 11.34             # 99 %
CONFIRM_HITS = 4
TENTATIVE_MAX_AGE = 10
TENTATIVE_MAX_MISS = 3
CONFIRMED_MAX_MISS = 60       # 3 s de persistance à l'arrêt complet
MAX_TRACKS = 6
MAX_JUMP = 2.5                # m
TENTATIVE_MIN_PTS = 2
GHOST_SUPPRESS = True
GHOST_AZ = np.radians(10)
GHOST_DR = (0.3, 1.8)
GHOST_FRAMES = 10

# ======================= AFFICHAGE =======================
TRAIL_LEN = 40
SHOW_TENTATIVE = False
DISPLAY_SMOOTH = 0.35
USE_VR = True
COLORS = [(255, 80, 80), (80, 160, 255), (80, 220, 120),
          (255, 180, 50), (200, 110, 255), (60, 220, 220)]


# =====================================================================
#  DÉCODAGE DU FLUX UART
# =====================================================================
def decode_tlvs(data, frame_num, n_tlv):
    xyzv = np.zeros((0, 4))
    snr = None
    off = 0
    for _ in range(n_tlv):
        if off + 8 > len(data):
            break
        ttype, tlen = struct.unpack('<II', data[off:off + 8])
        off += 8
        payload = data[off:off + tlen]
        off += tlen
        if ttype == 1:
            n = len(payload) // 16
            xyzv = np.frombuffer(payload[:n * 16], dtype='<f4').reshape(n, 4).astype(float)
        elif ttype == 7:
            n = len(payload) // 4
            snr = np.frombuffer(payload[:n * 4], dtype='<u2').reshape(n, 2)[:, 0] * 0.1

    n = len(xyzv)
    if snr is None or len(snr) != n:
        snr = np.full(n, 99.0)
    pts = np.column_stack([xyzv, snr]) if n else np.zeros((0, 5))
    if n:
        pts[:, 3] *= VR_SIGN
    return {'frame_num': frame_num, 'points': pts}


def extract_frames(buffer):
    frames = []
    while True:
        idx = buffer.find(MAGIC)
        if idx < 0:
            return frames, buffer[-7:]
        buffer = buffer[idx:]
        if len(buffer) < HEADER_LEN:
            return frames, buffer
        h = struct.unpack('<8I', buffer[8:40])
        total_len, frame_num, n_tlv = h[1], h[3], h[6]
        if total_len < HEADER_LEN or total_len > 100_000:
            buffer = buffer[8:]
            continue
        if len(buffer) < total_len:
            return frames, buffer
        frames.append(decode_tlvs(buffer[HEADER_LEN:total_len], frame_num, n_tlv))
        buffer = buffer[total_len:]


# =====================================================================
#  LIAISON SÉRIE / REJEU
# =====================================================================
def serial_source(out_q, stop, record):
    try:
        _serial_source(out_q, stop, record)
    except Exception as e:
        print(f'\n[ERREUR] {e}')
    finally:
        stop.set()


def _serial_source(out_q, stop, record):
    import serial

    print(f'[CFG] Envoi de {CFG_FILE} sur {CFG_PORT}')
    cfg = serial.Serial(CFG_PORT, 115200, timeout=0.3)
    with open(CFG_FILE) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('%'):
                continue
            cfg.write((line + '\n').encode())
            time.sleep(0.05)
            resp = cfg.read(400).decode(errors='ignore')
            if any(w in resp for w in ('rror', 'not recognized', 'nvalid', 'failed')):
                print(f'[CFG] ERREUR sur "{line}" -> {" ".join(resp.split())}')
    cfg.close()
    print('[CFG] Initialisation validée.')

    ser = serial.Serial(DATA_PORT, 921600, timeout=0.05)
    ser.reset_input_buffer()
    buffer = b''
    try:
        while not stop.is_set():
            chunk = ser.read(4096)
            if chunk:
                buffer += chunk
            frames, buffer = extract_frames(buffer)
            for fr in frames:
                if record is not None:
                    record.append(fr)
                out_q.put(fr)
    finally:
        ser.close()
        try:
            cfg = serial.Serial(CFG_PORT, 115200, timeout=0.3)
            cfg.write(b'sensorStop\n')
            cfg.close()
        except Exception:
            pass


def replay_source(path, out_q, stop):
    with open(path, 'rb') as f:
        frames = pickle.load(f)
    print(f'[REJEU] {len(frames)} trames lues depuis {path}')
    for fr in frames:
        if stop.is_set():
            break
        out_q.put(fr)
        time.sleep(FRAME_PERIOD)


# =====================================================================
#  FILTRAGE ET TRACKING EKF
# =====================================================================
class Track:
    _next_id = 1

    def __init__(self, x, y, vr, initial_pts=None):
        self.id = Track._next_id
        Track._next_id += 1
        r = max(0.3, np.hypot(x, y))
        self.s = np.array([x, y, vr * x / r, vr * y / r])
        self.P = np.diag([0.3 ** 2, 0.3 ** 2, 1.0, 1.0])
        self.hits = 1
        self.age = 1
        self.missed = 0
        self.confirmed = False
        self.close_count = 0
        self.shadow_count = 0
        self.trail = deque([(x, y)], maxlen=TRAIL_LEN)
        self.recent_pts = deque(maxlen=10)
        self.class_label = "INCONNU"
        self.confidence = 0.0
        if initial_pts is not None and len(initial_pts):
            self.recent_pts.append(initial_pts)

    def predict(self, dt):
        F = np.eye(4)
        F[0, 2] = F[1, 3] = dt
        G = np.array([[dt * dt / 2, 0], [0, dt * dt / 2], [dt, 0], [0, dt]])
        Q = SIGMA_ACCEL ** 2 * G @ G.T
        self.s = F @ self.s
        self.P = F @ self.P @ F.T + Q
        self.age += 1

    def _model(self):
        x, y, vx, vy = self.s
        r = max(0.3, np.hypot(x, y))
        cross = vx * y - x * vy
        h = np.array([x, y, (x * vx + y * vy) / r])
        if not USE_VR:
            return h, np.array([[1.0, 0, 0, 0], [0, 1.0, 0, 0], [0, 0, 0, 0]])
        H = np.array([[1.0, 0.0, 0.0, 0.0],
                      [0.0, 1.0, 0.0, 0.0],
                      [y * cross / r ** 3, -x * cross / r ** 3, x / r, y / r]])
        return h, H

    @staticmethod
    def _R(mx, my):
        r = max(0.3, np.hypot(mx, my))
        th = np.arctan2(mx, my)
        J = np.array([[np.sin(th), r * np.cos(th)],
                      [np.cos(th), -r * np.sin(th)]])
        R = np.zeros((3, 3))
        R[:2, :2] = (J @ np.diag([SIGMA_RANGE ** 2, SIGMA_ANGLE ** 2]) @ J.T
                     + SIGMA_BODY ** 2 * np.eye(2))
        R[2, 2] = SIGMA_VR ** 2 if USE_VR else 1e6
        return R

    def gate(self, z):
        h, H = self._model()
        R = self._R(z[0], z[1])
        y = z - h
        S = H @ self.P @ H.T + R
        d2 = float(y @ np.linalg.solve(S, y))
        return d2, (y, H, R, S)

    def update(self, cache, pts=None):
        y, H, R, S = cache
        K = self.P @ H.T @ np.linalg.inv(S)
        self.s = self.s + K @ y
        A = np.eye(4) - K @ H
        self.P = A @ self.P @ A.T + K @ R @ K.T
        speed = np.hypot(self.s[2], self.s[3])
        if speed > MAX_SPEED:
            self.s[2:] *= MAX_SPEED / speed
        self.hits += 1
        self.missed = 0
        if self.hits >= CONFIRM_HITS:
            self.confirmed = True
        self.trail.append((self.s[0], self.s[1]))
        if pts is not None and len(pts):
            self.recent_pts.append(pts)
        self._evaluate_ai()

    def coast(self):
        self.missed += 1
        self.s[2:] *= VEL_DECAY
        self.trail.append((self.s[0], self.s[1]))

    def _evaluate_ai(self):
        if AI_MODEL is None or not self.recent_pts:
            return
        pts_all = np.vstack(list(self.recent_pts))
        if len(pts_all) < 2:
            return
        feats = np.array([[
            len(pts_all),
            float(np.mean(pts_all[:, 4])),
            float(np.mean(np.abs(pts_all[:, 3]))),
            float(np.std(pts_all[:, 3])),
            float(np.std(pts_all[:, 0])),
            float(np.std(pts_all[:, 1]))
        ]])
        try:
            self.class_label = AI_MODEL.predict(feats)[0]
            if hasattr(AI_MODEL, "predict_proba"):
                self.confidence = float(np.max(AI_MODEL.predict_proba(feats)))
        except Exception:
            pass

    @property
    def pos(self):
        return float(self.s[0]), float(self.s[1])

    @property
    def vel(self):
        return float(self.s[2]), float(self.s[3])


class Tracker:
    def __init__(self):
        self.tracks = []
        self.last_frame = None
        self.last_mask = np.zeros(0, bool)
        self.hist = deque(maxlen=12)
        self.votes = [0, 0]
        self.vr_status = 'Vérification Doppler...'
        self.vr_reported = False

    def _check_vr_sign(self, clusters, frame_num):
        lag = 10
        old = next((c for f, c in self.hist if f == frame_num - lag), None)
        self.hist.append((frame_num, clusters))
        if not old:
            return
        for c in clusters:
            if c['n'] < 2:
                continue
            x, y, vr = c['z']
            d = [np.hypot(x - o['z'][0], y - o['z'][1]) for o in old]
            k = int(np.argmin(d))
            if d[k] > 1.2:
                continue
            ox, oy, ovr = old[k]['z']
            rate = (np.hypot(x, y) - np.hypot(ox, oy)) / (lag * FRAME_PERIOD)
            vr_mean = 0.5 * (vr + ovr)
            if abs(rate) > 0.4 and abs(vr_mean) > 0.3:
                self.votes[0 if np.sign(rate) == np.sign(vr_mean) else 1] += 1
        ok, bad = self.votes
        if ok + bad >= 30:
            if bad > 2 * ok:
                self.vr_status = f'SIGNE DOPPLER INVERSE : régler VR_SIGN = {-VR_SIGN:.1f}'
            elif ok > 2 * bad:
                self.vr_status = 'Signe Doppler OK'
            else:
                self.vr_status = f'Signe Doppler incertain ({ok} ok / {bad} inverses)'
            if not self.vr_reported:
                print(f'[DOPPLER] {self.vr_status}')
                self.vr_reported = 'incertain' not in self.vr_status

    def _dt(self, frame_num):
        if self.last_frame is None or frame_num <= self.last_frame:
            dt = FRAME_PERIOD
        else:
            dt = min(20, frame_num - self.last_frame) * FRAME_PERIOD
        self.last_frame = frame_num
        return dt

    @staticmethod
    def _cluster(pts):
        if len(pts) == 0:
            return []
        labels = DBSCAN(eps=DBSCAN_EPS, min_samples=DBSCAN_MIN_SAMPLES).fit_predict(pts[:, :2])
        clusters = []
        for lb in np.unique(labels):
            if lb < 0:
                continue
            p = pts[labels == lb]
            w = np.maximum(p[:, 4], 1e-3)
            z = np.array([np.average(p[:, 0], weights=w),
                          np.average(p[:, 1], weights=w),
                          np.average(p[:, 3], weights=w)])
            clusters.append({'z': z, 'n': len(p), 'pts': p})
        return clusters

    def _merge(self):
        drop = set()
        for i, a in enumerate(self.tracks):
            for b in self.tracks[i + 1:]:
                close = (np.hypot(a.s[0] - b.s[0], a.s[1] - b.s[1]) < MERGE_DIST and
                         np.hypot(a.s[2] - b.s[2], a.s[3] - b.s[3]) < MERGE_DV)
                if not close:
                    continue
                a.close_count += 1
                b.close_count += 1
                if min(a.close_count, b.close_count) >= MERGE_FRAMES:
                    drop.add(id(b) if a.hits >= b.hits else id(a))
        for t in self.tracks:
            if id(t) not in drop and not any(
                    np.hypot(t.s[0] - o.s[0], t.s[1] - o.s[1]) < MERGE_DIST
                    for o in self.tracks if o is not t):
                t.close_count = 0
        self.tracks = [t for t in self.tracks if id(t) not in drop]

    def _ghosts(self):
        conf = [t for t in self.tracks if t.confirmed]
        drop = set()
        for t in conf:
            rt, at = np.hypot(t.s[0], t.s[1]), np.arctan2(t.s[0], t.s[1])
            behind = False
            for o in conf:
                if o is t or o.hits < t.hits:
                    continue
                ro, ao = np.hypot(o.s[0], o.s[1]), np.arctan2(o.s[0], o.s[1])
                if abs(at - ao) < GHOST_AZ and GHOST_DR[0] < rt - ro < GHOST_DR[1]:
                    behind = True
                    break
            t.shadow_count = t.shadow_count + 1 if behind else 0
            if t.shadow_count >= GHOST_FRAMES:
                drop.add(id(t))
        self.tracks = [t for t in self.tracks if id(t) not in drop]

    def step(self, points, frame_num):
        dt = self._dt(frame_num)
        for t in self.tracks:
            t.predict(dt)

        if len(points):
            if POINT_CLEANER is not None:
                # 1. Nettoyage point par point par IA
                x, y, vr, snr = points[:, 0], points[:, 1], points[:, 3], points[:, 4]
                r = np.hypot(x, y)
                theta = np.arctan2(x, y)
                delta_vr = np.abs(vr - np.median(vr))
                feats = np.column_stack([x, y, r, theta, vr, snr, delta_vr])
                
                # Prédiction du filtre IA (1 = signal valide, 0 = écho/bruit)
                ai_valid = (POINT_CLEANER.predict(feats) == 1)
                # Garde-fou physique : élimination du champ ultra-proche (< 1.2 m : table)
                mask = ai_valid & (y >= ROI_Y[0])
            else:
                # 2. Filtrage géométrique de repli
                x, y, snr = points[:, 0], points[:, 1], points[:, 4]
                mask = ((x >= ROI_X[0]) & (x <= ROI_X[1]) &
                        (y >= ROI_Y[0]) & (y <= ROI_Y[1]) & (snr >= MIN_SNR))
        else:
            mask = np.zeros(0, bool)

        self.last_mask = mask
        clusters = self._cluster(points[mask]) if len(points) else []
        self._check_vr_sign(clusters, frame_num)

        used_t, used_c = set(), set()
        if self.tracks and clusters:
            cost = np.full((len(self.tracks), len(clusters)), 1e6)
            caches = {}
            for i, t in enumerate(self.tracks):
                for j, c in enumerate(clusters):
                    if np.hypot(c['z'][0] - t.s[0], c['z'][1] - t.s[1]) > MAX_JUMP:
                        continue
                    if not t.confirmed and c['n'] < TENTATIVE_MIN_PTS:
                        continue
                    d2, cache = t.gate(c['z'])
                    if d2 < GATE_CHI2:
                        cost[i, j] = d2
                        caches[i, j] = cache
            rows, cols = linear_sum_assignment(cost)
            for i, j in zip(rows, cols):
                if cost[i, j] < GATE_CHI2:
                    self.tracks[i].update(caches[i, j], clusters[j]['pts'])
                    used_t.add(i)
                    used_c.add(j)

        for i, t in enumerate(self.tracks):
            if i not in used_t:
                t.coast()

        # Naissance : exclusion spatiale renforcée et rejet des cibles immobiles
        for j, c in enumerate(clusters):
            if j in used_c or c['n'] < BIRTH_MIN_PTS:
                continue
            if len(self.tracks) >= MAX_TRACKS:
                break
            cx, cy, cv = c['z']

            if abs(cv) < MIN_BIRTH_SPEED:
                continue

            if any(np.hypot(t.s[0] - cx, t.s[1] - cy) < BIRTH_EXCLUSION
                   or t.gate(c['z'])[0] < 2 * GATE_CHI2 for t in self.tracks):
                continue
            self.tracks.append(Track(cx, cy, cv, initial_pts=c['pts']))

        self._merge()
        if GHOST_SUPPRESS:
            self._ghosts()

        alive = []
        for t in self.tracks:
            if t.confirmed:
                ok = t.missed < CONFIRMED_MAX_MISS
            else:
                ok = t.missed < TENTATIVE_MAX_MISS and t.age <= TENTATIVE_MAX_AGE
            if ok:
                alive.append(t)
        self.tracks = alive


# =====================================================================
#  AFFICHAGE PYQTGRAPH
# =====================================================================
def run_gui(q, stop, tracker):
    import pyqtgraph as pg
    from pyqtgraph.Qt import QtCore

    app = pg.mkQApp('Suivi AWR1843')
    win = pg.GraphicsLayoutWidget(title='Suivi Radar AWR1843BOOST')
    win.resize(1250, 850)
    plot = win.addPlot(row=0, col=0)
    info = win.addLabel('', row=0, col=1, justify='left')
    win.ci.layout.setColumnStretchFactor(0, 3)
    win.ci.layout.setColumnStretchFactor(1, 1)

    plot.setAspectLocked(True)
    plot.setXRange(*ROI_X, padding=0.02)
    plot.setYRange(0, ROI_Y[1] + 0.5, padding=0.02)
    plot.showGrid(x=True, y=True, alpha=0.25)
    plot.setLabel('bottom', 'X (m)')
    plot.setLabel('left', 'Y (m)')

    rx = [ROI_X[0], ROI_X[1], ROI_X[1], ROI_X[0], ROI_X[0]]
    ry = [ROI_Y[0], ROI_Y[0], ROI_Y[1], ROI_Y[1], ROI_Y[0]]
    plot.plot(rx, ry, pen=pg.mkPen((80, 120, 255), width=1))
    a = np.radians(np.linspace(-60, 60, 80))
    for r in range(2, int(ROI_Y[1]) + 1, 2):
        plot.plot(r * np.sin(a), r * np.cos(a), pen=pg.mkPen((70, 70, 70)))
    plot.plot([0], [0], symbol='t1', symbolSize=18, symbolBrush='w', pen=None)

    raw_sc = pg.ScatterPlotItem(size=5, brush=pg.mkBrush(130, 130, 130, 110), pen=None)
    kept_sc = pg.ScatterPlotItem(size=7, brush=pg.mkBrush(255, 255, 255, 220), pen=None)
    plot.addItem(raw_sc)
    plot.addItem(kept_sc)

    items = {}
    smooth = {}
    st = {'last': None, 'lost': 0, 'n': 0, 't0': time.time(), 'fps': 0.0}

    def get_items(tid, color):
        if tid not in items:
            it = {
                'trail': plot.plot([], [], pen=pg.mkPen(color, width=2)),
                'arrow': plot.plot([], [], pen=pg.mkPen(color, width=3)),
                'marker': pg.ScatterPlotItem(pen=pg.mkPen('k', width=2)),
                'label': pg.TextItem(color=color, anchor=(0, 1)),
            }
            plot.addItem(it['marker'])
            plot.addItem(it['label'])
            items[tid] = it
        return items[tid]

    def remove_items(tid):
        for obj in items.pop(tid).values():
            plot.removeItem(obj)
        smooth.pop(tid, None)

    def tick():
        if stop.is_set() and q.empty():
            app.quit()
            return
        latest = None
        while True:
            try:
                fr = q.get_nowait()
            except queue.Empty:
                break
            tracker.step(fr['points'], fr['frame_num'])
            if st['last'] is not None and fr['frame_num'] > st['last'] + 1:
                st['lost'] += fr['frame_num'] - st['last'] - 1
            st['last'] = fr['frame_num']
            st['n'] += 1
            latest = fr

        now = time.time()
        if now - st['t0'] >= 1.0:
            st['fps'] = st['n'] / (now - st['t0'])
            st['n'] = 0
            st['t0'] = now
        if latest is None:
            return

        pts, mask = latest['points'], tracker.last_mask
        if len(pts) and len(mask) == len(pts):
            raw_sc.setData(pts[~mask, 0], pts[~mask, 1])
            kept_sc.setData(pts[mask, 0], pts[mask, 1])
        else:
            raw_sc.setData([], [])
            kept_sc.setData([], [])

        live_ids = set()
        lines = []
        for t in sorted(tracker.tracks, key=lambda t: t.id):
            if not t.confirmed and not SHOW_TENTATIVE:
                continue
            live_ids.add(t.id)
            color = COLORS[t.id % len(COLORS)]
            it = get_items(t.id, color)
            x, y = t.pos
            if t.id not in smooth:
                smooth[t.id] = [np.array([x, y]), deque(maxlen=TRAIL_LEN)]
            sp, strail = smooth[t.id]
            sp += DISPLAY_SMOOTH * (np.array([x, y]) - sp)
            strail.append(sp.copy())
            x, y = float(sp[0]), float(sp[1])
            vx, vy = t.vel
            speed = np.hypot(vx, vy)
            tr = np.array(strail)
            it['trail'].setData(tr[:, 0], tr[:, 1])

            tag = f"#{t.id}"
            if AI_MODEL and t.class_label != "INCONNU":
                tag += f" [{t.class_label.upper()}]"

            if t.confirmed:
                coasting = t.missed > 5
                it['marker'].setData([x], [y], size=18,
                                     brush=pg.mkBrush(*color, 60 if coasting else 255))
                it['label'].setText(tag)
                if speed > 0.3 and not coasting:
                    it['arrow'].setData([x, x + vx], [y, y + vy])
                else:
                    it['arrow'].setData([], [])
            else:
                it['marker'].setData([x], [y], size=9, brush=pg.mkBrush(*color, 90))
                it['label'].setText('')
                it['arrow'].setData([], [])

            it['label'].setPos(x + 0.15, y + 0.15)
            status = 'CONF' if t.confirmed else f'tent. {t.hits}/{CONFIRM_HITS}'
            hexcol = '#%02x%02x%02x' % color
            lines.append(f'<span style="color:{hexcol}"><b>{tag}</b> ({status})</span><br>'
                         f'&nbsp;dist {np.hypot(x, y):5.2f} m &nbsp; v {speed:4.2f} m/s<br>'
                         f'&nbsp;confiance IA : {t.confidence * 100:.0f}%<br>')
        for tid in list(items):
            if tid not in live_ids:
                remove_items(tid)

        n_conf = sum(t.confirmed for t in tracker.tracks)
        banner = (f'<span style="color:#ff5050;font-size:15pt"><b>CIBLE DÉTECTÉE ({n_conf})</b></span>'
                  if n_conf else
                  '<span style="color:#50d070;font-size:15pt"><b>Zone libre</b></span>')
        n_kept = int(mask.sum()) if len(mask) else 0
        mode_filtre = "Filtre IA" if POINT_CLEANER is not None else "Filtre GEO"
        plot.setTitle(f'{banner} &nbsp; FPS {st["fps"]:.1f} &nbsp; '
                      f'trame {latest["frame_num"]} &nbsp; pts {len(pts)} ({n_kept} {mode_filtre})')
        col = '#ff5050' if 'INVERSE' in tracker.vr_status else '#aaaaaa'
        info.setText(('<br>'.join(lines) if lines else '<i>aucune piste</i>')
                     + f'<br><br><span style="color:{col}">{tracker.vr_status}</span>')

    timer = QtCore.QTimer()
    timer.timeout.connect(tick)
    timer.start(30)
    win.show()
    try:
        app.exec() if hasattr(app, 'exec') else app.exec_()
    finally:
        stop.set()


# =====================================================================
#  POINT D'ENTRÉE
# =====================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--record', action='store_true', help='enregistre la session dans un .pkl')
    ap.add_argument('--replay', metavar='FICHIER', help='rejoue un fichier .pkl')
    args = ap.parse_args()

    q = queue.Queue()
    stop = threading.Event()
    record = [] if args.record else None

    if args.replay:
        src = threading.Thread(target=replay_source, args=(args.replay, q, stop), daemon=True)
    else:
        src = threading.Thread(target=serial_source, args=(q, stop, record), daemon=True)
    src.start()

    try:
        run_gui(q, stop, Tracker())
    finally:
        stop.set()
        time.sleep(0.3)
        if record:
            name = time.strftime('session_%Y%m%d_%H%M%S.pkl')
            with open(name, 'wb') as f:
                pickle.dump(record, f)
            print(f'[REC] {len(record)} trames enregistrées dans {name}')


if __name__ == '__main__':
    main()