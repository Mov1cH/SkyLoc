"""
human_tracker.py - Suivi de personnes avec l'AWR1843BOOST (0-12 m)

Corrections par rapport a radar_tracker.py :
  1. dt calcule a partir du numero de trame (et non plus de time.time())
  2. TOUTES les trames passent dans le tracker (et plus seulement la derniere affichee)
  3. EKF : la vitesse radiale mesuree par la carte entre dans la mesure
  4. Bruit de mesure polaire (distance precise, angle imprecis) -> portail elliptique
  5. Bruit de process "acceleration aleatoire" dimensionne pour un humain
  6. Une piste confirmee survit 2 s sans mesure (personne qui s'arrete)
  7. Affichage PyQtGraph : plus de clear() ni de redessin complet a chaque trame
  8. Enregistrement / rejeu pour regler les parametres sans refaire les essais

Installation :
  pip install numpy scipy scikit-learn pyserial pyqtgraph PyQt5

Utilisation :
  python human_tracker.py                        live
  python human_tracker.py --record               live + sauvegarde session_AAAAMMJJ_HHMMSS.pkl
  python human_tracker.py --replay session.pkl   rejoue un enregistrement (sans la carte)
"""

import argparse
import pickle
import queue
import struct
import threading
import time
from collections import deque

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import DBSCAN

# ======================= LIAISON =======================
# None = detection automatique des deux ports de la carte (recommande).
# Pour forcer : CFG_PORT = 'COM3', DATA_PORT = 'COM4'
CFG_PORT = None               # "XDS110 Class Application/User UART"
DATA_PORT = None              # "XDS110 Class Auxiliary Data Port"
CFG_FILE = 'humain_track.cfg'
MAGIC = b'\x02\x01\x04\x03\x06\x05\x08\x07'
HEADER_LEN = 40
FRAME_PERIOD = 0.050          # s -- doit correspondre a la periode de frameCfg

# ======================= ZONE ET FILTRES POINTS =======================
ROI_X = (-6.0, 6.0)
ROI_Y = (0.5, 12.0)
MIN_SNR = 10.0                # dB. Monter si fausses alarmes, baisser si pertes
VR_SIGN = 1.0                 # mettre -1.0 si les pistes "decrochent" des qu'on marche

# ======================= CLUSTERING =======================
DBSCAN_EPS = 0.7              # m
DBSCAN_MIN_SAMPLES = 1        # un point isole peut former un cluster...
BIRTH_MIN_PTS = 2             # ...mais il en faut 2 pour creer une piste
BIRTH_EXCLUSION = 1.0         # m : pas de nouvelle piste a cote d'une piste existante
MERGE_DIST = 0.8              # m : deux pistes plus proches que ca...
MERGE_DV = 0.8                # m/s : ...et de meme vitesse...
MERGE_FRAMES = 8              # ...pendant 8 trames = une seule personne, on fusionne

# ======================= EKF =======================
SIGMA_RANGE = 0.12            # m
SIGMA_ANGLE = np.radians(6)   # rad
SIGMA_VR = 0.30               # m/s
SIGMA_BODY = 0.35             # m : le centroide se balade sur le corps
SIGMA_ACCEL = 2.0             # m/s^2 : un humain accelere, tourne, s'arrete
VEL_DECAY = 0.90              # par trame sans mesure : la personne ralentit
MAX_SPEED = 3.0               # m/s

# ======================= GESTION DES PISTES =======================
GATE_CHI2 = 11.34             # chi2 a 3 ddl, 99 %
CONFIRM_HITS = 4              # ~200 ms avant d'afficher une piste
TENTATIVE_MAX_AGE = 10        # piste non confirmee apres 10 trames -> supprimee
TENTATIVE_MAX_MISS = 3
CONFIRMED_MAX_MISS = 40       # 2 s : couvre une personne immobile
MAX_TRACKS = 6
MAX_JUMP = 2.0                # m : un humain ne se teleporte pas. Au-dela, le point n'est pas associe
TENTATIVE_MIN_PTS = 2         # une piste pas encore confirmee ne se nourrit que de vrais amas
GHOST_SUPPRESS = True         # supprime l'echo fantome situe juste derriere une vraie cible
GHOST_AZ = np.radians(10)     # meme direction a +/-10 deg...
GHOST_DR = (0.3, 1.8)         # ...et 0.3 a 1.8 m plus loin = echo multi-trajet
GHOST_FRAMES = 10             # pendant 0.5 s

# ======================= AFFICHAGE =======================
TRAIL_LEN = 40                # 2 s de trace
SHOW_TENTATIVE = False        # True = affiche aussi les pistes pas encore confirmees
DISPLAY_SMOOTH = 0.35         # lissage de l'AFFICHAGE seulement (1 = aucun, 0.2 = tres lisse)
USE_VR = True                 # False = le filtre ignore la vitesse Doppler (test)
COLORS = [(255, 80, 80), (80, 160, 255), (80, 220, 120),
          (255, 180, 50), (200, 110, 255), (60, 220, 220)]


# =====================================================================
#  DECODAGE DU FLUX UART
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
        if ttype == 1:                                   # points detectes
            n = len(payload) // 16
            xyzv = np.frombuffer(payload[:n * 16], dtype='<f4').reshape(n, 4).astype(float)
        elif ttype == 7:                                 # side info : SNR, bruit
            n = len(payload) // 4
            snr = np.frombuffer(payload[:n * 4], dtype='<u2').reshape(n, 2)[:, 0] * 0.1

    n = len(xyzv)
    if snr is None or len(snr) != n:
        snr = np.full(n, 99.0)                           # pas de side info : on ne filtre pas
    pts = np.column_stack([xyzv, snr]) if n else np.zeros((0, 5))
    if n:
        pts[:, 3] *= VR_SIGN
    return {'frame_num': frame_num, 'points': pts}


def extract_frames(buffer):
    """Decoupe le flux en trames completes. Renvoie (trames, reste du buffer)."""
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
        if total_len < HEADER_LEN or total_len > 100_000:   # entete corrompu
            buffer = buffer[8:]
            continue
        if len(buffer) < total_len:
            return frames, buffer
        frames.append(decode_tlvs(buffer[HEADER_LEN:total_len], frame_num, n_tlv))
        buffer = buffer[total_len:]


# =====================================================================
#  SOURCES : carte en direct ou rejeu
# =====================================================================
def find_ports():
    """Trouve les deux ports COM de la carte TI. Renvoie (cfg, data)."""
    from serial.tools import list_ports
    ports = list(list_ports.comports())
    cfg_port, data_port = CFG_PORT, DATA_PORT
    for p in ports:
        desc = f'{p.description} {p.hwid}'.lower()
        if cfg_port is None and ('application/user' in desc or 'enhanced com' in desc):
            cfg_port = p.device
        if data_port is None and ('auxiliary data' in desc or 'standard com' in desc):
            data_port = p.device
    print('[PORTS] Ports visibles :')
    for p in ports:
        print(f'         {p.device:6s}  {p.description}')
    if not ports:
        print('         (aucun) -> la carte est-elle branchee ?')
    return cfg_port, data_port


def serial_source(out_q, stop, record):
    try:
        _serial_source(out_q, stop, record)
    except Exception as e:
        print(f'\n[ERREUR] {e}')
        print('[ERREUR] Verifiez le cable USB, fermez tout autre programme qui utilise')
        print('         la carte (ancien script, Demo Visualizer, TeraTerm), puis relancez.')
    finally:
        stop.set()                       # ferme aussi la fenetre


def _serial_source(out_q, stop, record):
    import serial

    cfg_port, data_port = find_ports()
    if cfg_port is None or data_port is None:
        raise RuntimeError(f'ports de la carte introuvables (config={cfg_port}, donnees={data_port}). '
                           'Renseignez CFG_PORT et DATA_PORT a la main en haut du script.')
    print(f'[PORTS] Config = {cfg_port}   Donnees = {data_port}')

    print(f'[CFG] Envoi de {CFG_FILE} sur {cfg_port}')
    cfg = serial.Serial(cfg_port, 115200, timeout=0.3)
    with open(CFG_FILE) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('%'):
                continue
            cfg.write((line + '\n').encode())
            time.sleep(0.05)
            resp = cfg.read(400).decode(errors='ignore')
            if any(w in resp for w in ('rror', 'not recognized', 'nvalid', 'xception', 'failed')):
                print(f'[CFG] ERREUR sur "{line}" -> {" ".join(resp.split())}')
    cfg.close()
    print('[CFG] OK')

    ser = serial.Serial(data_port, 921600, timeout=0.05)
    ser.reset_input_buffer()
    buffer = b''
    t_start = time.time()
    n_bytes = n_frames = 0
    warned = False
    try:
        while not stop.is_set():
            chunk = ser.read(4096)
            if chunk:
                buffer += chunk
                n_bytes += len(chunk)
            frames, buffer = extract_frames(buffer)
            n_frames += len(frames)
            if not warned and time.time() - t_start > 3 and n_frames == 0:
                warned = True
                print(f'[DATA] ATTENTION : aucune trame recue en 3 s ({n_bytes} octets). '
                      'Le capteur n\'a pas demarre : lancez diag_radar.py')
            for fr in frames:
                if record is not None:
                    record.append(fr)
                out_q.put(fr)
    finally:
        ser.close()
        try:
            cfg = serial.Serial(cfg_port, 115200, timeout=0.3)
            cfg.write(b'sensorStop\n')
            cfg.close()
        except Exception:
            pass
        print('[UART] arret')


def replay_source(path, out_q, stop):
    with open(path, 'rb') as f:
        frames = pickle.load(f)
    print(f'[REJEU] {len(frames)} trames depuis {path}')
    for fr in frames:
        if stop.is_set():
            break
        out_q.put(fr)
        time.sleep(FRAME_PERIOD)
    print('[REJEU] termine')


# =====================================================================
#  EKF : etat [x, y, vx, vy], mesure [x, y, vitesse radiale]
# =====================================================================
class Track:
    _next_id = 1

    def __init__(self, x, y, vr):
        self.id = Track._next_id
        Track._next_id += 1
        r = max(0.3, np.hypot(x, y))
        # la vitesse radiale mesuree donne deja une bonne vitesse initiale
        self.s = np.array([x, y, vr * x / r, vr * y / r])
        self.P = np.diag([0.3 ** 2, 0.3 ** 2, 1.0, 1.0])
        self.hits = 1
        self.age = 1
        self.missed = 0
        self.confirmed = False
        self.close_count = 0
        self.shadow_count = 0
        self.trail = deque([(x, y)], maxlen=TRAIL_LEN)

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
        """Bruit de mesure : precis en distance, imprecis en angle."""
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

    def update(self, cache):
        y, H, R, S = cache
        K = self.P @ H.T @ np.linalg.inv(S)
        self.s = self.s + K @ y
        A = np.eye(4) - K @ H
        self.P = A @ self.P @ A.T + K @ R @ K.T          # forme de Joseph
        speed = np.hypot(self.s[2], self.s[3])
        if speed > MAX_SPEED:
            self.s[2:] *= MAX_SPEED / speed
        self.hits += 1
        self.missed = 0
        if self.hits >= CONFIRM_HITS:
            self.confirmed = True
        self.trail.append((self.s[0], self.s[1]))

    def coast(self):
        self.missed += 1
        self.s[2:] *= VEL_DECAY
        self.trail.append((self.s[0], self.s[1]))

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
        self.hist = deque(maxlen=12)      # clusters des dernieres trames (verif signe)
        self.votes = [0, 0]               # [signe coherent, signe inverse]
        self.vr_status = 'verification du signe Doppler : marchez vers le radar puis eloignez-vous'
        self.vr_reported = False

    def _check_vr_sign(self, clusters, frame_num):
        """Compare la vitesse Doppler mesuree au deplacement reel des clusters.
        Independant du tracker : fonctionne meme si le suivi est mauvais."""
        lag = 10                                         # 0.5 s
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
                self.vr_status = ('SIGNE DOPPLER INVERSE : mettez VR_SIGN = %.1f en haut du script'
                                  % (-VR_SIGN))
            elif ok > 2 * bad:
                self.vr_status = 'signe Doppler OK'
            else:
                self.vr_status = 'signe Doppler incertain (%d ok / %d inverses)' % (ok, bad)
            if not self.vr_reported:
                print(f'[DOPPLER] {self.vr_status}  ({ok} coherents / {bad} inverses)')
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
            w = np.maximum(p[:, 4], 1e-3)                # ponderation par le SNR
            z = np.array([np.average(p[:, 0], weights=w),
                          np.average(p[:, 1], weights=w),
                          np.average(p[:, 3], weights=w)])
            clusters.append({'z': z, 'n': len(p)})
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
                    # on garde la piste la plus ancienne (identifiant stable a l'ecran)
                    drop.add(id(b) if a.hits >= b.hits else id(a))
        for t in self.tracks:
            if id(t) not in drop and not any(
                    np.hypot(t.s[0] - o.s[0], t.s[1] - o.s[1]) < MERGE_DIST
                    for o in self.tracks if o is not t):
                t.close_count = 0
        self.tracks = [t for t in self.tracks if id(t) not in drop]

    def _ghosts(self):
        """Une piste dans la meme direction qu'une autre, un peu plus loin, et plus
        recente, est un echo (rebond sur le sol ou un mur) : on la supprime."""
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

        # 1) filtre des points
        if len(points):
            x, y, snr = points[:, 0], points[:, 1], points[:, 4]
            mask = ((x >= ROI_X[0]) & (x <= ROI_X[1]) &
                    (y >= ROI_Y[0]) & (y <= ROI_Y[1]) & (snr >= MIN_SNR))
        else:
            mask = np.zeros(0, bool)
        self.last_mask = mask
        clusters = self._cluster(points[mask]) if len(points) else []
        self._check_vr_sign(clusters, frame_num)

        # 2) association : Mahalanobis + algorithme hongrois
        used_t, used_c = set(), set()
        if self.tracks and clusters:
            cost = np.full((len(self.tracks), len(clusters)), 1e6)
            caches = {}
            for i, t in enumerate(self.tracks):
                for j, c in enumerate(clusters):
                    if np.hypot(c['z'][0] - t.s[0], c['z'][1] - t.s[1]) > MAX_JUMP:
                        continue                         # saut physiquement impossible
                    if not t.confirmed and c['n'] < TENTATIVE_MIN_PTS:
                        continue                         # un point isole ne confirme rien
                    d2, cache = t.gate(c['z'])
                    if d2 < GATE_CHI2:
                        cost[i, j] = d2
                        caches[i, j] = cache
            rows, cols = linear_sum_assignment(cost)
            for i, j in zip(rows, cols):
                if cost[i, j] < GATE_CHI2:
                    self.tracks[i].update(caches[i, j])
                    used_t.add(i)
                    used_c.add(j)

        # 3) pistes sans mesure : on les laisse "planer"
        for i, t in enumerate(self.tracks):
            if i not in used_t:
                t.coast()

        # 4) naissance
        for j, c in enumerate(clusters):
            if j in used_c or c['n'] < BIRTH_MIN_PTS:
                continue
            if len(self.tracks) >= MAX_TRACKS:
                break
            cx, cy, cv = c['z']
            # un cluster dans le portail d'une piste existante est un morceau
            # de cette cible (bras, jambe, multi-trajet), pas une nouvelle cible
            if any(np.hypot(t.s[0] - cx, t.s[1] - cy) < BIRTH_EXCLUSION
                   or t.gate(c['z'])[0] < 2 * GATE_CHI2 for t in self.tracks):
                continue
            self.tracks.append(Track(cx, cy, cv))

        # 4b) fusion : deux pistes collees et de meme vitesse = une seule personne
        self._merge()
        if GHOST_SUPPRESS:
            self._ghosts()

        # 5) mort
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
def run_gui(q, stop, tracker, autoclose_ms=None):
    import pyqtgraph as pg
    from pyqtgraph.Qt import QtCore

    app = pg.mkQApp('Suivi humain AWR1843')
    win = pg.GraphicsLayoutWidget(title='Suivi humain - AWR1843BOOST')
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

    # decor fixe, dessine une seule fois : ROI, arcs de distance, radar
    rx = [ROI_X[0], ROI_X[1], ROI_X[1], ROI_X[0], ROI_X[0]]
    ry = [ROI_Y[0], ROI_Y[0], ROI_Y[1], ROI_Y[1], ROI_Y[0]]
    plot.plot(rx, ry, pen=pg.mkPen((80, 120, 255), width=1))
    a = np.radians(np.linspace(-60, 60, 80))
    for r in range(2, int(ROI_Y[1]) + 1, 2):
        plot.plot(r * np.sin(a), r * np.cos(a), pen=pg.mkPen((70, 70, 70)))
    for deg in (-60, -30, 0, 30, 60):
        t = np.radians(deg)
        plot.plot([0, ROI_Y[1] * np.sin(t)], [0, ROI_Y[1] * np.cos(t)],
                  pen=pg.mkPen((55, 55, 55)))
    plot.plot([0], [0], symbol='t1', symbolSize=18, symbolBrush='w', pen=None)

    raw_sc = pg.ScatterPlotItem(size=5, brush=pg.mkBrush(130, 130, 130, 110), pen=None)
    kept_sc = pg.ScatterPlotItem(size=7, brush=pg.mkBrush(255, 255, 255, 220), pen=None)
    plot.addItem(raw_sc)
    plot.addItem(kept_sc)

    items = {}   # id de piste -> objets graphiques (crees une fois, mis a jour ensuite)
    smooth = {}  # id de piste -> (position lissee, trace lissee)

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

    st = {'last': None, 'lost': 0, 'n': 0, 't0': time.time(), 'fps': 0.0}

    def tick():
        if stop.is_set() and q.empty():   # la source s'est arretee (erreur ou fin de rejeu live)
            app.quit()
            return
        latest = None
        while True:                       # on traite TOUTES les trames en attente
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

        # points bruts (gris) / points retenus (blancs)
        pts, mask = latest['points'], tracker.last_mask
        if len(pts) and len(mask) == len(pts):
            raw_sc.setData(pts[~mask, 0], pts[~mask, 1])
            kept_sc.setData(pts[mask, 0], pts[mask, 1])
        else:
            raw_sc.setData([], [])
            kept_sc.setData([], [])

        # pistes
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
            sp += DISPLAY_SMOOTH * (np.array([x, y]) - sp)      # le point affiche suit en douceur
            strail.append(sp.copy())
            x, y = float(sp[0]), float(sp[1])
            vx, vy = t.vel
            speed = np.hypot(vx, vy)
            tr = np.array(strail)
            it['trail'].setData(tr[:, 0], tr[:, 1])
            if t.confirmed:
                coasting = t.missed > 5            # plus de mesure : cercle creux
                it['marker'].setData([x], [y], size=18,
                                     brush=pg.mkBrush(*color, 60 if coasting else 255))
                it['label'].setText(f'#{t.id}')
                if speed > 0.3 and not coasting:
                    it['arrow'].setData([x, x + vx], [y, y + vy])   # vecteur = 1 s de deplacement
                else:
                    it['arrow'].setData([], [])
            else:
                it['marker'].setData([x], [y], size=9, brush=pg.mkBrush(*color, 90))
                it['label'].setText('')
                it['arrow'].setData([], [])
            it['label'].setPos(x + 0.15, y + 0.15)
            status = 'CONF' if t.confirmed else f'tent. {t.hits}/{CONFIRM_HITS}'
            hexcol = '#%02x%02x%02x' % color
            lines.append(f'<span style="color:{hexcol}"><b>#{t.id}</b> [{status}]</span><br>'
                         f'&nbsp;dist {np.hypot(x, y):5.2f} m &nbsp; v {speed:4.2f} m/s<br>'
                         f'&nbsp;manques {t.missed}')
        for tid in list(items):
            if tid not in live_ids:
                remove_items(tid)

        n_conf = sum(t.confirmed for t in tracker.tracks)
        banner = (f'<span style="color:#ff5050;font-size:15pt"><b>DÉTECTÉ ({n_conf})</b></span>'
                  if n_conf else
                  '<span style="color:#50d070;font-size:15pt"><b>Zone libre</b></span>')
        n_kept = int(mask.sum()) if len(mask) else 0
        plot.setTitle(f'{banner} &nbsp;&nbsp; FPS {st["fps"]:.1f} &nbsp; '
                      f'trame {latest["frame_num"]} &nbsp; perdues {st["lost"]} &nbsp; '
                      f'pts {len(pts)} ({n_kept} retenus)')
        col = '#ff5050' if 'INVERSE' in tracker.vr_status else '#aaaaaa'
        info.setText(('<br><br>'.join(lines) if lines else '<i>aucune piste</i>')
                     + f'<br><br><span style="color:{col}">{tracker.vr_status}</span>')

    timer = QtCore.QTimer()
    timer.timeout.connect(tick)
    timer.start(30)
    if autoclose_ms:
        QtCore.QTimer.singleShot(autoclose_ms, app.quit)
    win.show()
    try:
        app.exec() if hasattr(app, 'exec') else app.exec_()
    finally:
        stop.set()


# =====================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--record', action='store_true', help='enregistre la session')
    ap.add_argument('--replay', metavar='FICHIER', help='rejoue un enregistrement .pkl')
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
            print(f'[REC] {len(record)} trames -> {name}')


if __name__ == '__main__':
    main()
