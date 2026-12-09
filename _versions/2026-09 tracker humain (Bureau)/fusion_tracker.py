"""
fusion_tracker.py - Fusion Radar TI AWR1843BOOST + Webcam Mac
Projette les pistes radar 3D (X, Y, Z) directement sur le flux vidéo.

Commandes :
  python fusion_tracker.py                        # En direct avec webcam + radar
  python fusion_tracker.py --replay session.pkl   # Rejeu radar + webcam en direct
"""

import argparse
import os
import pickle
import queue
import struct
import threading
import time
from collections import deque

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import DBSCAN

# ======================= PARAMÈTRES OPTIQUES CAMÉRA =======================
# Calibrage approximatif pour webcam FaceTime 720p (1280x720)
FRAME_W = 1280
FRAME_H = 720
FOCAL_PX = 950.0       # Focale en pixels (~65° FOV horizontal)
CX = FRAME_W / 2.0
CY = FRAME_H / 2.0

# Décalage physique entre le capteur radar et la lentille de la caméra (en mètres)
# Exemple : radar posé 5 cm sous la webcam, centré
OFFSET_X = 0.00        # Droite / Gauche
OFFSET_Y = 0.05        # Recul
OFFSET_Z = -0.05       # Hauteur (radar sous la caméra)

# ======================= CONFIGURATION RADAR =======================

# Par l'auto-détection automatique :
import glob
ports = sorted(glob.glob('/dev/cu.usbmodem*'))
if len(ports) >= 2:
    CFG_PORT = ports[0]
    DATA_PORT = ports[1]
    print(f"[PORT] Ports radar détectés automatiquement : {CFG_PORT} et {DATA_PORT}")
else:
    CFG_PORT = None
    DATA_PORT = None

CFG_FILE = 'humain_track.cfg'
MAGIC = b'\x02\x01\x04\x03\x06\x05\x08\x07'
HEADER_LEN = 40
FRAME_PERIOD = 0.050

ROI_X = (-2.5, 2.0)
ROI_Y = (1.2, 3.5)
ROI_Z = (-0.5, 2.5)
MIN_SNR = 13.0

# ======================= IA LOCALE =======================
try:
    import joblib
    MODEL_PATH = 'human_model.joblib'
    AI_MODEL = joblib.load(MODEL_PATH) if os.path.exists(MODEL_PATH) else None
except Exception:
    AI_MODEL = None


# =====================================================================
#  PIPELINE TRACKING EKF 3D
# =====================================================================
class Track3D:
    _next_id = 1

    def __init__(self, x, y, z, vr, pts):
        self.id = Track3D._next_id
        Track3D._next_id += 1
        r = max(0.3, np.sqrt(x**2 + y**2 + z**2))
        self.s = np.array([x, y, z, vr * x / r, vr * y / r, vr * z / r])
        self.P = np.diag([0.2**2, 0.2**2, 0.3**2, 2.0, 2.0, 2.0])
        self.hits = 1
        self.missed = 0
        self.confirmed = False
        self.recent_pts = deque(maxlen=10)
        if len(pts):
            self.recent_pts.append(pts)
        self.class_label = "HUMAIN"
        self.confidence = 0.80

    def predict(self, dt):
        F = np.eye(6)
        F[0, 3] = F[1, 4] = F[2, 5] = dt
        Q = (4.0 ** 2) * np.eye(6) * (dt ** 2)
        self.s = F @ self.s
        self.P = F @ self.P @ F.T + Q

    def update(self, z_obs, pts):
        H = np.zeros((3, 6))
        H[0, 0] = H[1, 1] = H[2, 2] = 1.0
        R = np.diag([0.15**2, 0.15**2, 0.25**2])
        y = z_obs[:3] - H @ self.s
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.s = self.s + K @ y
        self.P = (np.eye(6) - K @ H) @ self.P
        self.hits += 1
        self.missed = 0
        if self.hits >= 3:
            self.confirmed = True
        if len(pts):
            self.recent_pts.append(pts)
        self._classify()

    def _classify(self):
        if not self.recent_pts:
            return
        pts_all = np.vstack(list(self.recent_pts))
        speed = np.linalg.norm(self.s[3:])
        vr_std = float(np.std(pts_all[:, 3]))
        z = self.s[2]

        if (z > 1.2 and vr_std > 0.6) or vr_std > 1.0 or speed > 3.5:
            self.class_label = "DRONE"
            self.confidence = min(0.99, 0.60 + vr_std * 0.25)
        else:
            self.class_label = "HUMAIN"
            self.confidence = 0.88


class Tracker3D:
    def __init__(self):
        self.tracks = []

    def step(self, points):
        for t in self.tracks:
            t.predict(FRAME_PERIOD)

        if not len(points):
            for t in self.tracks:
                t.missed += 1
            return

        # Filtrage spatial
        x, y, z, snr = points[:, 0], points[:, 1], points[:, 2], points[:, 4]
        mask = (x >= ROI_X[0]) & (x <= ROI_X[1]) & (y >= ROI_Y[0]) & (y <= ROI_Y[1]) & (snr >= MIN_SNR)
        pts_val = points[mask]

        clusters = []
        if len(pts_val) >= 2:
            labels = DBSCAN(eps=0.85, min_samples=2).fit_predict(pts_val[:, :3])
            for lb in np.unique(labels):
                if lb < 0:
                    continue
                p = pts_val[labels == lb]
                z_mean = np.mean(p[:, :4], axis=0)
                clusters.append({'z': z_mean, 'pts': p})

        # Association Kuhn-Munkres
        used_t, used_c = set(), set()
        if self.tracks and clusters:
            cost = np.zeros((len(self.tracks), len(clusters)))
            for i, t in enumerate(self.tracks):
                for j, c in enumerate(clusters):
                    cost[i, j] = np.linalg.norm(t.s[:3] - c['z'][:3])
            rows, cols = linear_sum_assignment(cost)
            for r, c in zip(rows, cols):
                if cost[r, c] < 1.8:
                    self.tracks[r].update(clusters[c]['z'], clusters[c]['pts'])
                    used_t.add(r)
                    used_c.add(c)

        for i, t in enumerate(self.tracks):
            if i not in used_t:
                t.missed += 1

        for j, c in enumerate(clusters):
            if j not in used_c and len(self.tracks) < 6:
                if np.abs(c['z'][3]) > 0.15 or np.std(c['pts'][:, 3]) > 0.35:
                    self.tracks.append(Track3D(c['z'][0], c['z'][1], c['z'][2], c['z'][3], c['pts']))

        self.tracks = [t for t in self.tracks if t.missed < (40 if t.confirmed else 3)]


# =====================================================================
#  PROJECTION 3D RADAR -> PIXELS CAMÉRA
# =====================================================================
def project_radar_to_camera(x, y, z):
    """Convertit un point (X, Y, Z) métrique radar en pixel écran (u, v)."""
    xc = x - OFFSET_X
    yc = max(0.2, y - OFFSET_Y)
    zc = z - OFFSET_Z

    # Modèle sténopé (Pinhole camera model)
    u = int(CX + (FOCAL_PX * (xc / yc)))
    v = int(CY - (FOCAL_PX * (zc / yc)))

    # Taille estimée de la boîte englobante projetée en pixels
    box_h = int(FOCAL_PX * (1.7 / yc))
    box_w = int(box_h * 0.5)

    return u, v, box_w, box_h


# =====================================================================
#  BOUCLE VIDÉO + OVERLAY HUD
# =====================================================================
def run_fusion(q_radar, stop):
    tracker = Tracker3D()
    cap = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)

    if not cap.isOpened():
        print("[ERREUR] Impossible d'ouvrir la webcam du Mac.")
        stop.set()
        return

    print("[CAMÉRA] Flux vidéo actif. Appuie sur 'q' pour quitter.")
    last_pts_count = 0

    while not stop.is_set():
        ret, frame = cap.read()
        if not ret:
            break

        # Vider la file radar pour prendre la trame la plus récente
        latest_pts = None
        while not q_radar.empty():
            try:
                fr = q_radar.get_nowait()
                tracker.step(fr['points'])
                latest_pts = fr['points']
            except queue.Empty:
                break

        if latest_pts is not None:
            last_pts_count = len(latest_pts)

        # Dessiner les cibles radar confirmées
        for t in tracker.tracks:
            if not t.confirmed:
                continue

            x, y, z = t.s[:3]
            speed = np.linalg.norm(t.s[3:])
            u, v, w, h = project_radar_to_camera(x, y, z)

            # Ne dessiner que si la cible est dans le champ de la caméra
            if 0 <= u < FRAME_W and 0 <= v < FRAME_H:
                color = (0, 220, 80) if t.class_label == "HUMAIN" else (0, 60, 255)

                # Boîte englobante
                x1, y1 = max(0, u - w // 2), max(0, v - h // 2)
                x2, y2 = min(FRAME_W - 1, u + w // 2), min(FRAME_H - 1, v + h // 2)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

                # Réticule central
                cv2.drawMarker(frame, (u, v), color, cv2.MARKER_CROSS, 20, 2)

                # Étiquette HUD
                tag = f"#{t.id} [{t.class_label}] {t.confidence*100:.0f}%"
                metrics = f"Dist: {y:.2f}m | Vit: {speed*3.6:.1f}km/h | Alt: {z:.2f}m"

                cv2.putText(frame, tag, (x1, max(25, y1 - 10)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)
                cv2.putText(frame, metrics, (x1, min(FRAME_H - 10, y2 + 20)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 1)

        # Bandeau général et télémétrie de diagnostic
        cv2.putText(frame, "RADAR AWR1843 + VISION ACTIFS", (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        cv2.putText(frame, f"Points radar : {last_pts_count} | Pistes : {len(tracker.tracks)}",
                    (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        cv2.imshow("SkyLoc - Fusion Radar-Vision", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    stop.set()


# =====================================================================
#  LIAISON UART / REJEU
# =====================================================================
def decode_tlvs(data, frame_num, n_tlv):
    xyzv, snr, off = np.zeros((0, 4)), None, 0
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
    return {'frame_num': frame_num, 'points': np.column_stack([xyzv, snr]) if n else np.zeros((0, 5))}


def extract_frames(buf):
    frames = []
    while True:
        idx = buf.find(MAGIC)
        if idx < 0:
            return frames, buf[-7:]
        buf = buf[idx:]
        if len(buf) < HEADER_LEN:
            return frames, buf
        h = struct.unpack('<8I', buf[8:40])
        total_len, frame_num, n_tlv = h[1], h[3], h[6]
        if total_len < HEADER_LEN or total_len > 100_000:
            buf = buf[8:]
            continue
        if len(buf) < total_len:
            return frames, buf
        frames.append(decode_tlvs(buf[HEADER_LEN:total_len], frame_num, n_tlv))
        buf = buf[total_len:]


def serial_reader(q, stop):
    import serial
    cfg = serial.Serial(CFG_PORT, 115200, timeout=0.3)
    with open(CFG_FILE) as f:
        for line in f:
            if line.strip() and not line.startswith('%'):
                cfg.write((line.strip() + '\n').encode())
                time.sleep(0.04)
    cfg.close()

    ser = serial.Serial(DATA_PORT, 921600, timeout=0.05)
    buf = b''
    try:
        while not stop.is_set():
            chunk = ser.read(4096)
            if chunk:
                buf += chunk
            frames, buf = extract_frames(buf)
            for fr in frames:
                q.put(fr)
    finally:
        ser.close()


def replay_reader(path, q, stop):
    with open(path, 'rb') as f:
        frames = pickle.load(f)
    for fr in frames:
        if stop.is_set():
            break
        q.put(fr)
        time.sleep(FRAME_PERIOD)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--replay', metavar='FICHIER', help='Rejoue un .pkl en incrustation sur la webcam')
    args = ap.parse_args()

    q = queue.Queue()
    stop = threading.Event()

    if args.replay:
        t_radar = threading.Thread(target=replay_reader, args=(args.replay, q, stop), daemon=True)
    else:
        t_radar = threading.Thread(target=serial_reader, args=(q, stop), daemon=True)
    t_radar.start()

    try:
        run_fusion(q, stop)
    finally:
        stop.set()


if __name__ == '__main__':
    main()