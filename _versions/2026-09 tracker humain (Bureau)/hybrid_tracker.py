"""
hybrid_tracker.py - Système radar hybride HUMAIN / DRONE (3D + Micro-Doppler)
Matériel : TI AWR1843BOOST sur macOS

Fonctionnalités :
  - Tracking EKF 3D (X, Y, Z, Vx, Vy, Vz)
  - Analyse micro-Doppler pour détection de rotors (hélices)
  - Profils commutables : Intérieur (filtres anti-murs) ou Extérieur (portée 30 m)
  - Classification hybride géométrique + modèle IA local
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

# ======================= MODÈLE LOCAL =======================
try:
    import joblib
    MODEL_PATH = 'human_model.joblib'
    AI_MODEL = joblib.load(MODEL_PATH) if os.path.exists(MODEL_PATH) else None
    if AI_MODEL:
        print(f"[IA] Modèle local '{MODEL_PATH}' connecté.")
    else:
        print("[IA] Modèle absent : classification heuristique physique active.")
except Exception as e:
    AI_MODEL = None
    print(f"[IA] Mode heuristique forcé ({e})")

# ======================= LIAISON SÉRIE MAC =======================
CFG_PORT = '/dev/cu.usbmodemR20910491'
DATA_PORT = '/dev/cu.usbmodemR20910494'
CFG_FILE = 'humain_track.cfg'
MAGIC = b'\x02\x01\x04\x03\x06\x05\x08\x07'
HEADER_LEN = 40
FRAME_PERIOD = 0.050

# ======================= CONSTANTES CINÉMATIQUES 3D =======================
SIGMA_RANGE = 0.12            # m
SIGMA_ANGLE = np.radians(5)   # rad
SIGMA_VR = 0.25               # m/s
SIGMA_ACCEL_BASE = 4.0        # m/s^2 (humain)
SIGMA_ACCEL_DRONE = 15.0      # m/s^2 (drone agile)
GATE_CHI2_3D = 13.28          # Seuil Chi-2 à 4 DDL (X, Y, Z, Vr) à 99 %
CONFIRM_HITS = 4
CONFIRMED_MAX_MISS = 50       # 2.5 secondes de persistance


# =====================================================================
#  DÉCODAGE DU FLUX UART 3D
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
        if ttype == 1:  # Point Cloud Cartésien 3D (X, Y, Z, Doppler)
            n = len(payload) // 16
            xyzv = np.frombuffer(payload[:n * 16], dtype='<f4').reshape(n, 4).astype(float)
        elif ttype == 7:  # Side Info (SNR, Bruit)
            n = len(payload) // 4
            snr = np.frombuffer(payload[:n * 4], dtype='<u2').reshape(n, 2)[:, 0] * 0.1

    n = len(xyzv)
    if snr is None or len(snr) != n:
        snr = np.full(n, 99.0)
    pts = np.column_stack([xyzv, snr]) if n else np.zeros((0, 5))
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
#  FILTRE DE KALMAN ÉTENDU 3D (EKF 6D)
# =====================================================================
class Track3D:
    _next_id = 1

    def __init__(self, x, y, z, vr, pts):
        self.id = Track3D._next_id
        Track3D._next_id += 1

        r = max(0.3, np.sqrt(x**2 + y**2 + z**2))
        # Vecteur d'état : [x, y, z, vx, vy, vz]
        self.s = np.array([x, y, z, vr * x / r, vr * y / r, vr * z / r])
        self.P = np.diag([0.25**2, 0.25**2, 0.35**2, 2.0, 2.0, 2.0])

        self.hits = 1
        self.age = 1
        self.missed = 0
        self.confirmed = False
        self.trail = deque([(x, y, z)], maxlen=40)
        self.recent_pts = deque(maxlen=10)
        if len(pts):
            self.recent_pts.append(pts)

        self.class_label = "INCONNU"
        self.confidence = 0.0
        self.micro_doppler = 0.0

    def predict(self, dt):
        F = np.eye(6)
        F[0, 3] = F[1, 4] = F[2, 5] = dt

        # Dynamique adaptative selon la classe supposée
        accel = SIGMA_ACCEL_DRONE if "DRONE" in self.class_label else SIGMA_ACCEL_BASE
        G = np.zeros((6, 3))
        G[:3, :] = np.eye(3) * (dt * dt / 2)
        G[3:, :] = np.eye(3) * dt
        Q = (accel ** 2) * (G @ G.T)

        self.s = F @ self.s
        self.P = F @ self.P @ F.T + Q
        self.age += 1

    def _model(self):
        x, y, z, vx, vy, vz = self.s
        r = max(0.3, np.sqrt(x**2 + y**2 + z**2))
        vr = (x * vx + y * vy + z * vz) / r
        h = np.array([x, y, z, vr])

        # Matrice jacobienne H (4 x 6)
        H = np.zeros((4, 6))
        H[0, 0] = H[1, 1] = H[2, 2] = 1.0
        H[3, 0] = (vx * r - x * vr) / (r ** 2)
        H[3, 1] = (vy * r - y * vr) / (r ** 2)
        H[3, 2] = (vz * r - z * vr) / (r ** 2)
        H[3, 3] = x / r
        H[3, 4] = y / r
        H[3, 5] = z / r
        return h, H

    def gate(self, z_obs):
        h, H = self._model()
        R = np.diag([SIGMA_RANGE**2, SIGMA_RANGE**2, SIGMA_RANGE**2, SIGMA_VR**2])
        y = z_obs - h
        S = H @ self.P @ H.T + R
        d2 = float(y @ np.linalg.solve(S, y))
        return d2, (y, H, R, S)

    def update(self, cache, pts):
        y, H, R, S = cache
        K = self.P @ H.T @ np.linalg.inv(S)
        self.s = self.s + K @ y
        A = np.eye(6) - K @ H
        self.P = A @ self.P @ A.T + K @ R @ K.T

        self.hits += 1
        self.missed = 0
        if self.hits >= CONFIRM_HITS:
            self.confirmed = True
        self.trail.append((self.s[0], self.s[1], self.s[2]))
        if len(pts):
            self.recent_pts.append(pts)
        self.classify()

    def coast(self):
        self.missed += 1
        self.s[3:] *= 0.92  # Décélération naturelle
        self.trail.append((self.s[0], self.s[1], self.s[2]))

    def classify(self):
        if not self.recent_pts:
            return
        pts_all = np.vstack(list(self.recent_pts))
        if len(pts_all) < 2:
            return

        x, y, z = self.s[:3]
        vx, vy, vz = self.s[3:]
        speed = np.sqrt(vx**2 + vy**2 + vz**2)
        vr_std = float(np.std(pts_all[:, 3]))
        self.micro_doppler = vr_std

        # Modèle IA local en priorité
        if AI_MODEL is not None:
            feats = np.array([[
                len(pts_all),
                float(np.mean(pts_all[:, 4])),
                float(speed),
                float(vr_std),
                float(np.std(pts_all[:, 0])),
                float(np.std(pts_all[:, 1]))
            ]])
            try:
                self.class_label = AI_MODEL.predict(feats)[0]
                if hasattr(AI_MODEL, "predict_proba"):
                    self.confidence = float(np.max(AI_MODEL.predict_proba(feats)))
                return
            except Exception:
                pass

        # Analyse heuristique physique hybride
        # Cas 1 : DRONE (altitude nette ou fort étalement micro-Doppler des pales ou grande vitesse)
        if (z > 1.2 and vr_std > 0.6) or vr_std > 1.1 or speed > 3.5:
            self.class_label = "DRONE"
            self.confidence = min(0.99, 0.65 + vr_std * 0.2)
        # Cas 2 : HUMAIN (corps au sol, vitesse piétonne, micro-Doppler modéré)
        elif z <= 1.2 and 0.2 <= speed <= 3.0 and vr_std <= 0.65:
            self.class_label = "HUMAIN"
            self.confidence = 0.85
        # Cas 3 : BRUIT / ÉCHO MUR
        else:
            self.class_label = "BRUIT"
            self.confidence = 0.50


# =====================================================================
#  GESTIONNAIRE HYBRIDE
# =====================================================================
class HybridTracker:
    def __init__(self, outdoor=False):
        self.tracks = []
        self.last_frame = None
        self.last_mask = np.zeros(0, bool)
        self.outdoor = outdoor

        # Définition des enveloppes physiques
        if self.outdoor:
            self.roi_x = (-15.0, 15.0)
            self.roi_y = (1.5, 30.0)
            self.roi_z = (-0.5, 10.0)
            self.min_snr = 10.0
            self.max_jump = 4.5
        else:
            self.roi_x = (-2.5, 2.0)
            self.roi_y = (1.2, 3.1)
            self.roi_z = (-0.5, 2.5)
            self.min_snr = 13.0
            self.max_jump = 2.5

    def _dt(self, frame_num):
        if self.last_frame is None or frame_num <= self.last_frame:
            dt = FRAME_PERIOD
        else:
            dt = min(15, frame_num - self.last_frame) * FRAME_PERIOD
        self.last_frame = frame_num
        return dt

    def step(self, points, frame_num):
        dt = self._dt(frame_num)
        for t in self.tracks:
            t.predict(dt)

        # 1. Filtrage spatial 3D
        if len(points):
            x, y, z, snr = points[:, 0], points[:, 1], points[:, 2], points[:, 4]
            mask = ((x >= self.roi_x[0]) & (x <= self.roi_x[1]) &
                    (y >= self.roi_y[0]) & (y <= self.roi_y[1]) &
                    (z >= self.roi_z[0]) & (z <= self.roi_z[1]) &
                    (snr >= self.min_snr))
        else:
            mask = np.zeros(0, bool)
        self.last_mask = mask

        pts_filt = points[mask] if len(points) else np.zeros((0, 5))

        # 2. Clustering DBSCAN 3D
        clusters = []
        if len(pts_filt) >= 2:
            labels = DBSCAN(eps=0.85, min_samples=2).fit_predict(pts_filt[:, :3])
            for lb in np.unique(labels):
                if lb < 0:
                    continue
                p = pts_filt[labels == lb]
                w = np.maximum(p[:, 4], 1e-3)
                z_obs = np.array([
                    np.average(p[:, 0], weights=w),
                    np.average(p[:, 1], weights=w),
                    np.average(p[:, 2], weights=w),
                    np.average(p[:, 3], weights=w)
                ])
                clusters.append({'z': z_obs, 'pts': p})

        # 3. Association Kuhn-Munkres
        used_t, used_c = set(), set()
        if self.tracks and clusters:
            cost = np.full((len(self.tracks), len(clusters)), 1e6)
            caches = {}
            for i, t in enumerate(self.tracks):
                for j, c in enumerate(clusters):
                    dist_3d = np.linalg.norm(c['z'][:3] - t.s[:3])
                    if dist_3d > self.max_jump:
                        continue
                    d2, cache = t.gate(c['z'])
                    if d2 < GATE_CHI2_3D:
                        cost[i, j] = d2
                        caches[i, j] = cache

            rows, cols = linear_sum_assignment(cost)
            for i, j in zip(rows, cols):
                if cost[i, j] < GATE_CHI2_3D:
                    self.tracks[i].update(caches[i, j], clusters[j]['pts'])
                    used_t.add(i)
                    used_c.add(j)

        for i, t in enumerate(self.tracks):
            if i not in used_t:
                t.coast()

        # 4. Naissance sécurisée de pistes
        for j, c in enumerate(clusters):
            if j in used_c or len(self.tracks) >= 8:
                continue
            cx, cy, cz, cv = c['z']
            vr_std = np.std(c['pts'][:, 3])

            # Rejet des amas immobiles SANS micro-Doppler (clutter pur)
            if abs(cv) < 0.15 and vr_std < 0.35:
                continue

            # Distance d'exclusion avec pistes existantes
            if any(np.linalg.norm(t.s[:3] - np.array([cx, cy, cz])) < 1.2 for t in self.tracks):
                continue

            self.tracks.append(Track3D(cx, cy, cz, cv, c['pts']))

        # 5. Nettoyage des pistes perdues
        self.tracks = [t for t in self.tracks if t.missed < (CONFIRMED_MAX_MISS if t.confirmed else 3)]


# =====================================================================
#  INTERFACE GRAPHIQUE HYBRIDE (VUE DESSUS ET ALTITUDE)
# =====================================================================
def run_gui(q, stop, tracker):
    import pyqtgraph as pg
    from pyqtgraph.Qt import QtCore

    app = pg.mkQApp('Radar Hybride')
    win = pg.GraphicsLayoutWidget(title='SkyLoc - Tracker Hybride Humain / Drone 3D')
    win.resize(1350, 850)

    # Vue de dessus (X / Y)
    p_top = win.addPlot(row=0, col=0, title="Vue plan horizontal (X / Y)")
    p_top.setAspectLocked(True)
    p_top.setXRange(*tracker.roi_x)
    p_top.setYRange(0, tracker.roi_y[1] + 0.5)
    p_top.showGrid(x=True, y=True, alpha=0.3)
    p_top.setLabel('bottom', 'X (m)')
    p_top.setLabel('left', 'Y (Profondeur m)')

    # Vue latérale (Altitude Z / Profondeur Y)
    p_side = win.addPlot(row=1, col=0, title="Vue élévation (Altitude Z / Profondeur Y)")
    p_side.setXRange(0, tracker.roi_y[1] + 0.5)
    p_side.setYRange(-0.5, tracker.roi_z[1] + 0.5)
    p_side.showGrid(x=True, y=True, alpha=0.3)
    p_side.setLabel('bottom', 'Y (m)')
    p_side.setLabel('left', 'Z (Altitude m)')

    info = win.addLabel('', row=0, col=1, rowspan=2, justify='left')
    win.ci.layout.setColumnStretchFactor(0, 3)
    win.ci.layout.setColumnStretchFactor(1, 1)

    sc_top = pg.ScatterPlotItem(size=6, pen=None)
    sc_side = pg.ScatterPlotItem(size=6, pen=None)
    p_top.addItem(sc_top)
    p_side.addItem(sc_side)

    # Symboles de pistes
    track_plots = {}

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
            latest = fr

        if latest is None:
            return

        pts, mask = latest['points'], tracker.last_mask
        if len(pts) and len(mask) == len(pts):
            p_val = pts[mask]
            sc_top.setData(p_val[:, 0], p_val[:, 1], brush=pg.mkBrush(200, 200, 255, 200))
            sc_side.setData(p_val[:, 1], p_val[:, 2], brush=pg.mkBrush(200, 200, 255, 200))
        else:
            sc_top.setData([], [])
            sc_side.setData([], [])

        lines = [f"<b>MODE : {'EXTÉRIEUR (30 m)' if tracker.outdoor else 'INTÉRIEUR'}</b><br>"]
        active_ids = set()

        for t in tracker.tracks:
            if not t.confirmed:
                continue
            active_ids.add(t.id)
            x, y, z = t.s[:3]
            vx, vy, vz = t.s[3:]
            speed = np.sqrt(vx**2 + vy**2 + vz**2)

            # Couleur selon la cible
            if t.class_label == "DRONE":
                color = (255, 60, 60)      # Rouge vif
            elif t.class_label == "HUMAIN":
                color = (60, 220, 100)     # Vert
            else:
                color = (255, 200, 50)     # Jaune

            if t.id not in track_plots:
                m_top = pg.ScatterPlotItem(size=14, pen=pg.mkPen('w', width=1))
                m_side = pg.ScatterPlotItem(size=14, pen=pg.mkPen('w', width=1))
                lbl = pg.TextItem(anchor=(0, 1))
                p_top.addItem(m_top)
                p_top.addItem(lbl)
                p_side.addItem(m_side)
                track_plots[t.id] = (m_top, m_side, lbl)

            mt, ms, lb = track_plots[t.id]
            mt.setData([x], [y], brush=pg.mkBrush(*color))
            ms.setData([y], [z], brush=pg.mkBrush(*color))
            tag = f"#{t.id} [{t.class_label}]"
            lb.setText(tag)
            lb.setColor(color)
            lb.setPos(x + 0.2, y + 0.2)

            lines.append(
                f"<b style='color:rgb{color}'>{tag}</b><br>"
                f" &bull; Alt: <b>{z:4.2f} m</b> | Dist: {np.sqrt(x**2+y**2):4.2f} m<br>"
                f" &bull; Vit: <b>{speed * 3.6:4.1f} km/h</b> ({speed:4.2f} m/s)<br>"
                f" &bull; Rotor micro-Doppler: {t.micro_doppler:4.2f} m/s<br>"
                f" &bull; Confiance: {t.confidence * 100:.0f}%<br>"
            )

        for tid in list(track_plots):
            if tid not in active_ids:
                mt, ms, lb = track_plots.pop(tid)
                p_top.removeItem(mt)
                p_side.removeItem(ms)
                p_top.removeItem(lb)

        info.setText("<br>".join(lines))

    timer = QtCore.QTimer()
    timer.timeout.connect(tick)
    timer.start(30)
    win.show()
    try:
        app.exec() if hasattr(app, 'exec') else app.exec_()
    finally:
        stop.set()


# =====================================================================
#  LIAISON MATÉRIELLE / REJEU
# =====================================================================
def serial_source(out_q, stop):
    import serial
    print(f'[CFG] Configuration de la carte...')
    cfg = serial.Serial(CFG_PORT, 115200, timeout=0.3)
    with open(CFG_FILE) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('%'):
                continue
            cfg.write((line + '\n').encode())
            time.sleep(0.04)
    cfg.close()

    ser = serial.Serial(DATA_PORT, 921600, timeout=0.05)
    ser.reset_input_buffer()
    buf = b''
    try:
        while not stop.is_set():
            chunk = ser.read(4096)
            if chunk:
                buf += chunk
            frames, buf = extract_frames(buf)
            for fr in frames:
                out_q.put(fr)
    finally:
        ser.close()


def replay_source(path, out_q, stop):
    with open(path, 'rb') as f:
        frames = pickle.load(f)
    print(f'[REPLAY] Lecture de {len(frames)} trames...')
    for fr in frames:
        if stop.is_set():
            break
        out_q.put(fr)
        time.sleep(FRAME_PERIOD)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--outdoor', action='store_true', help='Active la portée 30 m et la détection haute altitude')
    ap.add_argument('--replay', metavar='FICHIER', help='Rejoue une session .pkl')
    args = ap.parse_args()

    q = queue.Queue()
    stop = threading.Event()
    tracker = HybridTracker(outdoor=args.outdoor)

    if args.replay:
        src = threading.Thread(target=replay_source, args=(args.replay, q, stop), daemon=True)
    else:
        src = threading.Thread(target=serial_source, args=(q, stop), daemon=True)
    src.start()

    try:
        run_gui(q, stop, tracker)
    finally:
        stop.set()


if __name__ == '__main__':
    main()