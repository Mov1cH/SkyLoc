"""
drone_tracker.py - Detection / suivi de DRONE avec l'AWR1843BOOST (0-20 m)
Derive de human_tracker.py (qui reste inchange pour les personnes).

Differences avec la version "humains" :
  - configuration radar drone_track.cfg : vitesse max ~11 m/s (contre 4.5), portee ~20 m,
    suppression du fouillis statique TI activee (le drone bouge ou ses helices tournent)
  - pas de filtre "hauteur humaine" : on garde ce qui vole AU-DESSUS du radar (altitude Z)
  - cible petite (peu de points) : une piste peut naitre d'un seul point qui bouge
  - dynamique drone : accelerations fortes, vol stationnaire (piste figee 4 s max sans mesure)
  - affichage de l'ALTITUDE et de la dispersion Doppler (helices) ; classement "DRONE"
    si la cible vole a plus de DRONE_MIN_ALT au-dessus du radar OU si ses helices
    donnent une forte dispersion Doppler. Ces deux seuils sont a regler sur vos essais
    (lancer avec --record --debug : tracks.csv contient alt et spread).

Utilisation :
  python drone_tracker.py                        direct
  python drone_tracker.py --record --debug       direct + enregistrement + CSV de debug
  python drone_tracker.py --replay session.pkl   rejoue un enregistrement
Clavier : H aide | R decor | P points | E ellipses | Espace pause | S capture | Echap quitter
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
CFG_FILE = 'drone_track.cfg'
MAGIC = b'\x02\x01\x04\x03\x06\x05\x08\x07'
HEADER_LEN = 40
FRAME_PERIOD = 0.050          # s -- doit correspondre a la periode de frameCfg

# ======================= ZONE ET FILTRES POINTS =======================
ROI_X = (-8.0, 8.0)          # m
ROI_Y = (0.5, 20.0)           # m
MIN_SNR = 9.0                 # dB : un drone renvoie peu d'energie
SNR_REF_RANGE = 2.0           # m : seuil SNR renforce seulement tout pres du radar
                              #     (une vraie cible proche renvoie un echo fort ; le bruit non)
Z_RANGE = (-0.5, 12.0)        # m au-dessus du radar : sous -0.5 m = echo de sol

# ======================= FOUILLIS STATIQUE (murs, meubles) =======================
CLUTTER_CELL = 0.3            # m : taille des cases de la carte
CLUTTER_VR = 0.12             # m/s : un point plus lent que ca est "statique"
CLUTTER_TAU = 20.0            # s : temps d'apprentissage (une personne arretee ~8 s n'y entre pas)
CLUTTER_THR = 0.35            # case occupee > 35 % du temps = fouillis
STATIC_ASSOC_DIST = 0.0       # m : un amas IMMOBILE ne nourrit une piste que s'il est a moins
                              # de cette distance. 0 = jamais : une personne arretee renvoie
                              # tres peu de points, les points immobiles proches sont presque
                              # toujours un objet fixe (porte, extincteur) qui "aspire" la piste.
SINGLE_PT_DIST = 2.0          # m : un drone renvoie souvent un seul point
                              # s'il est a moins de 0.6 m d'elle (sinon : echo sur un mur)
LATERAL_VR = 0.4              # m/s : si la vitesse RADIALE prevue de la piste est sous ce seuil
                              # (la personne va de gauche a droite ou s'arrete), le radar la voit
                              # "immobile" (Doppler ~0) : on accepte alors les amas immobiles
LATERAL_ASSOC_DIST = 0.6      # m
STOP_HOLD_MISS = 80           # trames (4 s) : une piste confirmee LENTE (personne arretee,
                              # demi-tour) reste figee a sa derniere position aussi longtemps
STOP_SPEED = 0.5              # m/s : en dessous = vol stationnaire
BIRTH_MIN_VR_RMS = 0.3        # m/s : il faut que ca bouge (deplacement ou helices)
                              # (0 = off. Les reflets fixes de la salle ne creent plus de pistes)
VR_SIGN = 1.0                 # mettre -1.0 si les pistes "decrochent" des qu'on marche
X_SIGN = -1.0                 # -1 = miroir gauche/droite (radar qui inverse les cotes). 1 = brut

# ======================= CLUSTERING =======================
DBSCAN_EPS = 1.0              # m : les points d'un drone lointain sont epars en angle
DBSCAN_VR_SCALE = 0.25         # m par m/s : la vitesse Doppler entre dans le clustering
                              # (separe deux personnes proches qui ne bougent pas pareil). 0 = off
DBSCAN_MIN_SAMPLES = 1        # un point isole peut former un cluster...
BIRTH_MIN_PTS = 1             # un drone renvoie souvent 1 seul point...
BIRTH_EXCLUSION = 0.8         # m
MERGE_DIST = 0.6              # m
MERGE_DV = 1.5                # m/s
MERGE_FRAMES = 8              # ...pendant 8 trames = une seule personne, on fusionne

# ======================= EKF =======================
SIGMA_RANGE = 0.12            # m
SIGMA_ANGLE = np.radians(12)  # rad (mesure en salle le 05/11 : ~13 deg au-dela de 2 m)
SIGMA_VR = 1.5                # m/s : les helices dispersent la vitesse Doppler
SIGMA_BODY = 0.3              # m
SIGMA_ACCEL = 8.0             # m/s^2 : un drone accelere / vire fort
VEL_DECAY = 0.97              # par trame sans mesure (un drone glisse)
MAX_SPEED = 15.0              # m/s

# ======================= GESTION DES PISTES =======================
GATE_CHI2 = 11.34             # chi2 a 3 ddl, 99 %
CONFIRM_HITS = 6              # ...donc confirmation un peu plus longue (0.3 s)
TENTATIVE_MAX_AGE = 10        # piste non confirmee apres 10 trames -> supprimee
TENTATIVE_MAX_MISS = 3
CONFIRMED_MAX_MISS = 40       # 2 s : couvre une personne immobile
MAX_TRACKS = 6
MAX_JUMP = 3.0                # m
TENTATIVE_MIN_PTS = 1
GHOST_SUPPRESS = True         # supprime l'echo fantome situe juste derriere une vraie cible
GHOST_AZ = np.radians(10)     # meme direction a +/-10 deg...
GHOST_DR = (0.3, 3.0)         # echo multi-trajet derriere la cible
GHOST_FRAMES = 10             # pendant 0.5 s

# ======================= AFFICHAGE =======================
TRAIL_LEN = 40                # 2 s de trace
SHOW_TENTATIVE = False        # True = affiche aussi les pistes pas encore confirmees
DISPLAY_SMOOTH = 0.35         # lissage de l'AFFICHAGE pres du radar (1 = aucun, 0.2 = tres lisse)
DISPLAY_SMOOTH_FAR = 0.12     # lissage a DISPLAY_FAR_RANGE et au-dela : l'erreur laterale
DISPLAY_FAR_RANGE = 5.0       # grandit avec la distance (erreur = distance x erreur d'angle)
USE_VR = True                 # False = le filtre ignore la vitesse Doppler (test)
DRONE_MIN_ALT = 1.0           # m au-dessus du radar : au-dela = "DRONE" (a regler)
DRONE_MIN_SPREAD = 1.5        # m/s : dispersion Doppler typique des helices (a regler)
ALT_SMOOTH = 0.3              # lissage de l'altitude affichee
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
        pts[:, 0] *= X_SIGN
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
    # macOS / Linux : les deux ports s'appellent "XDS110 ... CMSIS-DAP".
    # Le premier (ex. usbmodemXXXX1) = config, le second (usbmodemXXXX4) = donnees.
    xds = sorted(p.device for p in ports
                 if 'xds110' in f'{p.description} {p.hwid}'.lower() and '/tty.' not in p.device)
    if len(xds) >= 2:
        cfg_port = cfg_port or xds[0]
        data_port = data_port or xds[-1]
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
        self.alt = 0.0
        self.spread = 0.0
        self.last_speed = 0.0        # vitesse a la derniere mesure (stationnaire ou pas)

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
        self.last_speed = float(np.hypot(self.s[2], self.s[3]))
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


class ClutterMap:
    """Carte d'occupation des points STATIQUES, apprise lentement (moyenne exponentielle).
    Un mur est occupe en permanence -> appris. Une personne qui s'arrete quelques
    secondes ne l'est pas assez longtemps -> reste visible."""

    def __init__(self):
        nx = int(np.ceil((ROI_X[1] - ROI_X[0]) / CLUTTER_CELL)) + 1
        ny = int(np.ceil((ROI_Y[1] - ROI_Y[0]) / CLUTTER_CELL)) + 1
        self.occ = np.zeros((nx, ny))
        self.shape = (nx, ny)
        self.n = 0

    def reset(self):
        self.occ[:] = 0
        self.n = 0

    @property
    def learning(self):
        return self.n < int(2.0 / FRAME_PERIOD)

    def _cells(self, pts):
        ix = np.clip(((pts[:, 0] - ROI_X[0]) / CLUTTER_CELL).astype(int), 0, self.shape[0] - 1)
        iy = np.clip(((pts[:, 1] - ROI_Y[0]) / CLUTTER_CELL).astype(int), 0, self.shape[1] - 1)
        return ix, iy

    def update(self, pts, dt):
        # prechauffage : moyenne simple sur les premieres trames (le mur est appris
        # en ~1 s), puis moyenne exponentielle lente. Demarrer la piece vide si possible.
        self.n += 1
        a = max(min(1.0, dt / CLUTTER_TAU), 1.0 / self.n)
        hit = np.zeros(self.shape)
        if len(pts):
            st = pts[np.abs(pts[:, 3]) < CLUTTER_VR]
            if len(st):
                ix, iy = self._cells(st)
                hit[ix, iy] = 1.0
                # une case voisine compte aussi (le mur "tremble" d'une case)
                hit = np.maximum(hit, 0.5 * np.maximum.reduce([
                    np.roll(hit, 1, 0), np.roll(hit, -1, 0), np.roll(hit, 1, 1), np.roll(hit, -1, 1)]))
        self.occ += a * (hit - self.occ)

    def is_clutter(self, pts):
        if len(pts) == 0:
            return np.zeros(0, bool)
        ix, iy = self._cells(pts)
        return (self.occ[ix, iy] > CLUTTER_THR) & (np.abs(pts[:, 3]) < CLUTTER_VR)


def is_drone(t):
    return t.alt > DRONE_MIN_ALT or t.spread > DRONE_MIN_SPREAD


class Tracker:
    def __init__(self):
        self.tracks = []
        self.clutter = ClutterMap()
        self.last_frame = None
        self.last_mask = np.zeros(0, bool)
        self.last_clutter = np.zeros(0, bool)
        self.last_clusters = []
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
        feat = np.column_stack([pts[:, 0], pts[:, 1], DBSCAN_VR_SCALE * pts[:, 3]])
        labels = DBSCAN(eps=DBSCAN_EPS, min_samples=DBSCAN_MIN_SAMPLES).fit_predict(feat)
        clusters = []
        for lb in np.unique(labels):
            if lb < 0:
                continue
            p = pts[labels == lb]
            w = np.maximum(p[:, 4], 1e-3)                # ponderation par le SNR
            z = np.array([np.average(p[:, 0], weights=w),
                          np.average(p[:, 1], weights=w),
                          np.average(p[:, 3], weights=w)])
            vr_rms = float(np.sqrt(np.average(p[:, 3] ** 2, weights=w)))
            alt = float(np.average(p[:, 2], weights=w))
            spread = float(p[:, 3].max() - p[:, 3].min()) if len(p) > 1 else 0.0
            clusters.append({'z': z, 'n': len(p), 'vr_rms': vr_rms, 'alt': alt, 'spread': spread})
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
            x, y, z, snr = points[:, 0], points[:, 1], points[:, 2], points[:, 4]
            r = np.maximum(np.hypot(x, y), 0.3)
            snr_thr = MIN_SNR + 20 * np.log10(np.maximum(SNR_REF_RANGE / r, 1.0))
            mask = ((x >= ROI_X[0]) & (x <= ROI_X[1]) &
                    (y >= ROI_Y[0]) & (y <= ROI_Y[1]) & (snr >= snr_thr) &
                    (z >= Z_RANGE[0]) & (z <= Z_RANGE[1]))
            self.clutter.update(points[mask], dt)
            clut = self.clutter.is_clutter(points)
            self.last_clutter = clut.copy()
            mask &= ~clut
        else:
            mask = np.zeros(0, bool)
            self.last_clutter = np.zeros(0, bool)
        self.last_mask = mask
        clusters = self._cluster(points[mask]) if len(points) else []
        self.last_clusters = clusters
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
                    if (c['n'] < 2 and
                            np.hypot(c['z'][0] - t.s[0], c['z'][1] - t.s[1]) > SINGLE_PT_DIST):
                        continue                         # point isole loin : reflet sur un mur
                    r_t = max(0.3, np.hypot(t.s[0], t.s[1]))
                    vr_pred = abs(t.s[0] * t.s[2] + t.s[1] * t.s[3]) / r_t
                    lim = LATERAL_ASSOC_DIST if vr_pred < LATERAL_VR else STATIC_ASSOC_DIST
                    if (c['vr_rms'] < BIRTH_MIN_VR_RMS and
                            np.hypot(c['z'][0] - t.s[0], c['z'][1] - t.s[1]) > lim):
                        continue                         # objet fixe a cote : ne pas s'y accrocher
                    d2, cache = t.gate(c['z'])
                    if d2 < GATE_CHI2:
                        cost[i, j] = d2
                        caches[i, j] = cache
            rows, cols = linear_sum_assignment(cost)
            for i, j in zip(rows, cols):
                if cost[i, j] < GATE_CHI2:
                    self.tracks[i].update(caches[i, j])
                    clusters[j]['track'] = self.tracks[i].id
                    tk = self.tracks[i]
                    tk.alt += ALT_SMOOTH * (clusters[j]['alt'] - tk.alt)
                    tk.spread = max(clusters[j]['spread'], 0.9 * tk.spread)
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
            if c['vr_rms'] < BIRTH_MIN_VR_RMS:
                continue                                 # amas immobile : mur, meuble...
            if len(self.tracks) >= MAX_TRACKS:
                break
            cx, cy, cv = c['z']
            # un cluster dans le portail d'une piste existante est un morceau
            # de cette cible (bras, jambe, multi-trajet), pas une nouvelle cible
            if any(np.hypot(t.s[0] - cx, t.s[1] - cy) < BIRTH_EXCLUSION
                   or t.gate(c['z'])[0] < 2 * GATE_CHI2 for t in self.tracks):
                continue
            self.tracks.append(Track(cx, cy, cv))
            c['track'] = self.tracks[-1].id
            self.tracks[-1].alt = c['alt']
            self.tracks[-1].spread = c['spread']

        # 4b) fusion : deux pistes collees et de meme vitesse = une seule personne
        self._merge()
        if GHOST_SUPPRESS:
            self._ghosts()

        # 5) mort
        alive = []
        for t in self.tracks:
            if t.confirmed:
                slow = t.last_speed < STOP_SPEED     # stationnaire AVANT de perdre la mesure
                ok = t.missed < (STOP_HOLD_MISS if slow else CONFIRMED_MAX_MISS)
            else:
                ok = t.missed < TENTATIVE_MAX_MISS and t.age <= TENTATIVE_MAX_AGE
            if ok:
                alive.append(t)
        self.tracks = alive


# =====================================================================
#  DEBUG : fichiers CSV
# =====================================================================
class DebugLogger:
    """Ecrit dans debug_AAAAMMJJ_HHMMSS/ :
       points.csv   tous les points recus (+ retenu / fouillis)
       clusters.csv les amas formes et la piste qui les a pris
       tracks.csv   l'etat de chaque piste a chaque trame
       params.txt   tous les reglages utilises
    et affiche chaque seconde la distance / l'angle des pistes confirmees
    (pour comparer au metre : ex. 4.51 m mesure au sol)."""

    def __init__(self):
        import os
        self.dir = time.strftime('debug_%Y%m%d_%H%M%S')
        os.makedirs(self.dir, exist_ok=True)
        self.fp = open(f'{self.dir}/points.csv', 'w', buffering=1)
        self.fc = open(f'{self.dir}/clusters.csv', 'w', buffering=1)
        self.ft = open(f'{self.dir}/tracks.csv', 'w', buffering=1)
        self.fp.write('frame,t,x,y,z,v,snr,dist,az_deg,kept,clutter\n')
        self.fc.write('frame,t,x,y,vr,n_pts,vr_rms,dist,az_deg,track\n')
        self.ft.write('frame,t,id,confirmed,x,y,vx,vy,speed,dist,az_deg,hits,missed,std_x,std_y,alt,spread,drone\n')
        g = globals()
        with open(f'{self.dir}/params.txt', 'w') as f:
            for k in sorted(g):
                if k.isupper() and isinstance(g[k], (int, float, str, tuple)):
                    f.write(f'{k} = {g[k]!r}\n')
        self.last_print = -1
        print(f'[DEBUG] fichiers dans {self.dir}/')

    def log(self, fr, tracker):
        f = fr['frame_num']
        t = f * FRAME_PERIOD
        pts, mask, clut = fr['points'], tracker.last_mask, tracker.last_clutter
        for i, p in enumerate(pts):
            kept = int(mask[i]) if i < len(mask) else 0
            cl = int(clut[i]) if i < len(clut) else 0
            self.fp.write(f'{f},{t:.3f},{p[0]:.3f},{p[1]:.3f},{p[2]:.3f},{p[3]:.3f},{p[4]:.1f},'
                          f'{np.hypot(p[0], p[1]):.3f},{np.degrees(np.arctan2(p[0], p[1])):.1f},'
                          f'{kept},{cl}\n')
        for c in tracker.last_clusters:
            x, y, vr = c['z']
            self.fc.write(f'{f},{t:.3f},{x:.3f},{y:.3f},{vr:.3f},{c["n"]},{c["vr_rms"]:.3f},'
                          f'{np.hypot(x, y):.3f},{np.degrees(np.arctan2(x, y)):.1f},'
                          f'{c.get("track", "")}\n')
        for tk in tracker.tracks:
            x, y = tk.pos
            vx, vy = tk.vel
            sx, sy = np.sqrt(np.diag(tk.P)[:2])
            self.ft.write(f'{f},{t:.3f},{tk.id},{int(tk.confirmed)},{x:.3f},{y:.3f},{vx:.3f},'
                          f'{vy:.3f},{np.hypot(vx, vy):.3f},{np.hypot(x, y):.3f},'
                          f'{np.degrees(np.arctan2(x, y)):.1f},{tk.hits},{tk.missed},'
                          f'{sx:.3f},{sy:.3f},{tk.alt:.3f},{tk.spread:.3f},{int(is_drone(tk))}\n')
        sec = int(t)
        if sec != self.last_print:
            self.last_print = sec
            conf = [tk for tk in tracker.tracks if tk.confirmed]
            txt = '  '.join(f'#{tk.id}: dist {np.hypot(*tk.pos):5.2f} m  az {np.degrees(np.arctan2(*tk.pos)):+5.1f} deg'
                            for tk in conf) or 'aucune piste'
            print(f'[DEBUG t={t:6.1f}s] pts {len(pts):3d} retenus {int(mask.sum()) if len(mask) else 0:3d} | {txt}')

    def close(self):
        for fh in (self.fp, self.fc, self.ft):
            fh.close()
        print(f'[DEBUG] fichiers ecrits dans {self.dir}/')


# =====================================================================
#  AFFICHAGE PYQTGRAPH
# =====================================================================
UI_BG = '#101318'
UI_PANEL = '#171b22'
UI_TEXT = '#d6dbe3'
UI_DIM = '#7d8592'
UI_RED = '#ff5a5a'
UI_GREEN = '#4fd27a'
UI_ORANGE = '#ffb347'
ELLIPSE_SIGMA = 2.0           # ellipse affichee = +/- 2 ecarts-types (~86 % de la position)


def _lateral_radial_sigma(t):
    """Incertitude de la piste en cm, decomposee en distance (radiale) et cote (laterale)."""
    x, y = t.s[0], t.s[1]
    th = np.arctan2(x, y)
    P = t.P[:2, :2]
    u_rad = np.array([np.sin(th), np.cos(th)])
    u_lat = np.array([np.cos(th), -np.sin(th)])
    return (float(np.sqrt(max(u_rad @ P @ u_rad, 0))) * 100,
            float(np.sqrt(max(u_lat @ P @ u_lat, 0))) * 100)


def _ellipse(t, n=40):
    vals, vecs = np.linalg.eigh(t.P[:2, :2])
    vals = np.sqrt(np.maximum(vals, 1e-6)) * ELLIPSE_SIGMA
    a = np.linspace(0, 2 * np.pi, n)
    pts = vecs @ np.vstack([vals[0] * np.cos(a), vals[1] * np.sin(a)])
    return pts[0] + t.s[0], pts[1] + t.s[1]


def run_gui(q, stop, tracker, autoclose_ms=None, dbg=None, recording=False, mode='live'):
    import os
    import signal
    import pyqtgraph as pg
    from pyqtgraph.Qt import QtCore, QtGui, QtWidgets

    pg.setConfigOptions(antialias=True, background=UI_BG, foreground=UI_TEXT)
    app = pg.mkQApp('SkyLoc - detection drone')

    # ---------------- fenetre : vue de dessus | panneau | barre d'etat ----------------
    win = QtWidgets.QWidget()
    win.setWindowTitle('SkyLoc - detection DRONE - AWR1843BOOST')
    win.resize(1300, 860)
    win.setStyleSheet(f'background:{UI_BG}; color:{UI_TEXT};')
    root = QtWidgets.QVBoxLayout(win)
    root.setContentsMargins(8, 8, 8, 4)
    body = QtWidgets.QHBoxLayout()
    root.addLayout(body, 1)

    pw = pg.PlotWidget()
    body.addWidget(pw, 1)
    plot = pw.getPlotItem()

    panel = QtWidgets.QLabel()
    panel.setFixedWidth(320)
    panel.setAlignment(QtCore.Qt.AlignTop | QtCore.Qt.AlignLeft)
    panel.setWordWrap(True)
    panel.setTextFormat(QtCore.Qt.RichText)
    panel.setStyleSheet(f'background:{UI_PANEL}; border-radius:8px; padding:12px; font-size:13px;')
    body.addWidget(panel)

    status = QtWidgets.QLabel()
    status.setStyleSheet(f'color:{UI_DIM}; font-size:12px; padding:4px 2px;')
    root.addWidget(status)

    # ---------------- decor fixe ----------------
    rmax = ROI_Y[1]
    plot.setAspectLocked(True)
    plot.setXRange(ROI_X[0] - 0.3, ROI_X[1] + 0.3, padding=0)
    plot.setYRange(-0.4, rmax + 0.4, padding=0)
    plot.showGrid(x=True, y=True, alpha=0.08)
    plot.setLabel('bottom', 'gauche  <-  X (m)  ->  droite')
    plot.setLabel('left', 'distance devant le radar  Y (m)')
    plot.setMenuEnabled(False)

    # champ de vue du radar (+/-60 deg), legerement colore
    a = np.radians(np.linspace(-60, 60, 120))
    fx = np.concatenate([[0], rmax * np.sin(a), [0]])
    fy = np.concatenate([[0], rmax * np.cos(a), [0]])
    fov = QtWidgets.QGraphicsPolygonItem(QtGui.QPolygonF(
        [QtCore.QPointF(float(px), float(py)) for px, py in zip(fx, fy)]))
    fov.setBrush(pg.mkBrush(70, 90, 130, 30))
    fov.setPen(pg.mkPen((90, 110, 140, 120), width=1))
    plot.addItem(fov)
    # arcs de distance tous les metres + etiquette
    for r in range(1, int(rmax) + 1):
        plot.plot(r * np.sin(a), r * np.cos(a),
                  pen=pg.mkPen((70, 78, 92), width=1, style=QtCore.Qt.DashLine if r % 2 else QtCore.Qt.SolidLine))
        lab = pg.TextItem(f'{r} m', color=(120, 128, 140), anchor=(0, 0.5))
        lab.setPos(r * np.sin(np.radians(62)) + 0.05, r * np.cos(np.radians(62)))
        plot.addItem(lab)
    for deg in (-60, -30, 0, 30, 60):
        t_ = np.radians(deg)
        plot.plot([0, rmax * np.sin(t_)], [0, rmax * np.cos(t_)], pen=pg.mkPen((55, 62, 74), width=1))
    # zone surveillee
    rx = [ROI_X[0], ROI_X[1], ROI_X[1], ROI_X[0], ROI_X[0]]
    ry = [ROI_Y[0], ROI_Y[0], ROI_Y[1], ROI_Y[1], ROI_Y[0]]
    plot.plot(rx, ry, pen=pg.mkPen((90, 140, 255, 160), width=1, style=QtCore.Qt.DotLine))
    plot.plot([0], [0], symbol='t1', symbolSize=20, symbolBrush=(240, 240, 240), symbolPen='k')
    radar_lab = pg.TextItem('RADAR', color=(200, 200, 200), anchor=(0.5, -0.3))
    radar_lab.setPos(0, 0)
    plot.addItem(radar_lab)

    clut_sc = pg.ScatterPlotItem(size=4, brush=pg.mkBrush(150, 60, 60, 110), pen=None)
    raw_sc = pg.ScatterPlotItem(size=5, brush=pg.mkBrush(130, 130, 130, 120), pen=None)
    kept_sc = pg.ScatterPlotItem(size=7, brush=pg.mkBrush(255, 255, 255, 230), pen=None)
    for it in (clut_sc, raw_sc, kept_sc):
        plot.addItem(it)

    ui = {'points': True, 'ellipses': True, 'pause': False, 'help': False}
    items = {}   # id de piste -> objets graphiques
    smooth = {}  # id de piste -> (position lissee, trace lissee)

    def get_items(tid, color):
        if tid not in items:
            it = {
                'ellipse': plot.plot([], [], pen=pg.mkPen((*color, 150), width=1),
                                     fillLevel=None),
                'trail': plot.plot([], [], pen=pg.mkPen((*color, 170), width=2)),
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

    # ---------------- raccourcis clavier ----------------
    Shortcut = getattr(QtGui, 'QShortcut', None) or QtWidgets.QShortcut
    shortcuts = []

    def relearn():
        tracker.clutter.reset()
        print('[FOUILLIS] reapprentissage du decor (2 s) : restez hors du champ ou en mouvement')

    def toggle(k):
        ui[k] = not ui[k]

    def screenshot():
        name = time.strftime('capture_%Y%m%d_%H%M%S.png')
        win.grab().save(name)
        print(f'[CAPTURE] {name}')

    def quit_():
        stop.set()
        app.quit()

    keys = (('R', relearn), ('P', lambda: toggle('points')), ('E', lambda: toggle('ellipses')),
            ('Space', lambda: toggle('pause')), ('S', screenshot), ('H', lambda: toggle('help')),
            ('Escape', quit_), ('Q', quit_))
    for key, fn in keys:
        sc = Shortcut(QtGui.QKeySequence(key), win)
        sc.activated.connect(fn)
        shortcuts.append(sc)

    # Ctrl+C dans le terminal : fermeture propre, 2e Ctrl+C = arret force
    n_int = [0]

    def on_sigint(*_):
        n_int[0] += 1
        if n_int[0] == 1:
            print('\n[ARRET] fermeture... (Ctrl+C encore une fois pour forcer)')
            quit_()
        else:
            os._exit(1)
    signal.signal(signal.SIGINT, on_sigint)
    print('[FOUILLIS] apprentissage du decor (2 s) : restez hors du champ ou en mouvement.')
    print('[CLAVIER] R decor | P points | E ellipses | Espace pause | S capture | H aide | Echap quitter')

    st = {'last': None, 'lost': 0, 'n': 0, 't0': time.time(), 'fps': 0.0, 'latest': None}

    def card(t, x, y, speed, hexcol):
        d = np.hypot(x, y)
        az = np.degrees(np.arctan2(x, y))
        s_rad, s_lat = _lateral_radial_sigma(t)
        if not t.confirmed:
            etat = f'<span style="color:{UI_DIM}">en confirmation {t.hits}/{CONFIRM_HITS}</span>'
        elif t.missed > 5:
            etat = f'<span style="color:{UI_ORANGE}">figee (plus de mesure {t.missed * FRAME_PERIOD:.1f} s)</span>'
        else:
            etat = f'<span style="color:{UI_GREEN}">suivie</span>'
        cote = 'droite' if az > 3 else 'gauche' if az < -3 else 'en face'
        kind = (f'<span style="color:{UI_RED}">DRONE</span>' if is_drone(t)
                else f'<span style="color:{UI_DIM}">cible (au sol ?)</span>')
        return (f'<div style="margin-top:8px"><span style="color:{hexcol}; font-size:16px"><b>&#9679; '
                f'#{t.id}</b></span> {kind} &nbsp; {etat}<br>'
                f'<span style="font-size:22px"><b>{d:4.2f} m</b></span> &nbsp; '
                f'{abs(az):4.1f}&deg; {cote}<br>'
                f'altitude <b>{t.alt:+.1f} m</b> (par rapport au radar)<br>'
                f'vitesse {speed:4.2f} m/s &nbsp; dispersion Doppler {t.spread:.1f} m/s<br>'
                f'<span style="color:{UI_DIM}">precision : &plusmn;{ELLIPSE_SIGMA * s_rad:.0f} cm en distance, '
                f'&plusmn;{ELLIPSE_SIGMA * s_lat:.0f} cm sur le cote</span></div>')

    def tick():
        if stop.is_set() and q.empty():
            app.quit()
            return
        latest = None
        while True:                       # on traite TOUTES les trames en attente
            try:
                fr = q.get_nowait()
            except queue.Empty:
                break
            tracker.step(fr['points'], fr['frame_num'])
            if dbg is not None:
                dbg.log(fr, tracker)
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
        if latest is None or ui['pause']:
            if ui['pause']:
                status.setText('<b style="color:#ffb347">PAUSE</b> (Espace pour reprendre)')
            return

        # ---- points ----
        pts, mask, clut = latest['points'], tracker.last_mask, tracker.last_clutter
        if ui['points'] and len(pts) and len(mask) == len(pts):
            cl = clut if len(clut) == len(pts) else np.zeros(len(pts), bool)
            other = ~mask & ~cl
            clut_sc.setData(pts[cl, 0], pts[cl, 1])
            raw_sc.setData(pts[other, 0], pts[other, 1])
            kept_sc.setData(pts[mask, 0], pts[mask, 1])
        else:
            for s_ in (clut_sc, raw_sc, kept_sc):
                s_.setData([], [])

        # ---- pistes ----
        live_ids = set()
        cards = []
        for t in sorted(tracker.tracks, key=lambda t: t.id):
            if not t.confirmed and not SHOW_TENTATIVE:
                continue
            live_ids.add(t.id)
            color = COLORS[t.id % len(COLORS)]
            hexcol = '#%02x%02x%02x' % color
            it = get_items(t.id, color)
            x, y = t.pos
            if t.id not in smooth:
                smooth[t.id] = [np.array([x, y]), deque(maxlen=TRAIL_LEN)]
            sp, strail = smooth[t.id]
            k = min(1.0, np.hypot(x, y) / DISPLAY_FAR_RANGE)
            alpha = DISPLAY_SMOOTH + k * (DISPLAY_SMOOTH_FAR - DISPLAY_SMOOTH)
            sp += alpha * (np.array([x, y]) - sp)
            strail.append(sp.copy())
            x, y = float(sp[0]), float(sp[1])
            vx, vy = t.vel
            speed = float(np.hypot(vx, vy))
            tr = np.array(strail)
            it['trail'].setData(tr[:, 0], tr[:, 1])
            if ui['ellipses']:
                ex, ey = _ellipse(t)
                it['ellipse'].setData(ex - t.s[0] + x, ey - t.s[1] + y)
            else:
                it['ellipse'].setData([], [])
            frozen = t.missed > 5
            if t.confirmed:
                it['marker'].setData([x], [y], size=20,
                                     brush=pg.mkBrush(*color, 70 if frozen else 255))
                it['label'].setHtml(f'<span style="color:{hexcol}; font-size:13px">'
                                    f'<b>#{t.id}{" DRONE" if is_drone(t) else ""}</b> '
                                    f'{np.hypot(x, y):.1f} m &middot; h {t.alt:+.1f} m</span>')
                if speed > 0.3 and not frozen:
                    it['arrow'].setData([x, x + vx], [y, y + vy])   # = 1 s de deplacement
                else:
                    it['arrow'].setData([], [])
            else:
                it['marker'].setData([x], [y], size=10, brush=pg.mkBrush(*color, 90))
                it['label'].setHtml('')
                it['arrow'].setData([], [])
            it['label'].setPos(x + 0.15, y + 0.15)
            cards.append(card(t, x, y, speed, hexcol))
        for tid in list(items):
            if tid not in live_ids:
                remove_items(tid)

        # ---- panneau ----
        n_conf = sum(t.confirmed for t in tracker.tracks)
        n_drone = sum(t.confirmed and is_drone(t) for t in tracker.tracks)
        if n_drone:
            banner = (f'<div style="background:{UI_RED}; color:white; padding:10px; border-radius:6px; '
                      f'font-size:20px"><b>DRONE DETECTE ({n_drone})</b></div>')
        elif n_conf:
            banner = (f'<div style="background:#5a4a1a; color:{UI_ORANGE}; padding:10px; '
                      f'border-radius:6px; font-size:20px"><b>Cible en mouvement ({n_conf})</b></div>')
        else:
            banner = (f'<div style="background:#1f3a2a; color:{UI_GREEN}; padding:10px; '
                      f'border-radius:6px; font-size:20px"><b>Zone libre</b></div>')
        extra = ''
        if tracker.clutter.learning:
            extra += (f'<p style="color:{UI_ORANGE}"><b>Apprentissage du decor...</b><br>'
                      f'restez hors du champ 2 s</p>')
        if recording or dbg is not None:
            what = ' + '.join(w for w, on in (('session', recording), ('debug CSV', dbg is not None)) if on)
            extra += f'<p style="color:{UI_RED}"><b>&#9679; ENREGISTREMENT</b> ({what})</p>'
        dop_col = UI_RED if 'INVERSE' in tracker.vr_status else UI_DIM
        help_ = (f'<p style="color:{UI_DIM}; font-size:12px; margin-top:14px">'
                 + ('<b>Clavier</b><br>R reapprendre le decor<br>P afficher/masquer les points<br>'
                    'E ellipses de precision<br>Espace pause<br>S capture d\'ecran (PNG)<br>'
                    'Echap / Q quitter<br><br><b>Legende</b><br>'
                    '&#9679; blanc : points retenus<br>&#9679; gris : points ecartes<br>'
                    '&#9679; rouge sombre : decor appris<br>ellipse : zone ou se trouve la '
                    'cible (s\'agrandit avec la distance)<br>fleche : deplacement en 1 s'
                    if ui['help'] else 'H : aide et legende') + '</p>')
        panel.setText(banner + extra
                      + (''.join(cards) if cards else f'<p style="color:{UI_DIM}">aucune cible suivie</p>')
                      + f'<p style="color:{dop_col}; font-size:12px; margin-top:14px">{tracker.vr_status}</p>'
                      + help_)

        n_kept = int(mask.sum()) if len(mask) else 0
        status.setText(f'{"REJEU" if mode == "replay" else "DIRECT"} &nbsp;|&nbsp; '
                       f'{st["fps"]:.0f} images/s &nbsp;|&nbsp; trame {latest["frame_num"]} &nbsp;|&nbsp; '
                       f'perdues {st["lost"]} &nbsp;|&nbsp; points {len(pts)} (retenus {n_kept}) '
                       f'&nbsp;|&nbsp; points: {"oui" if ui["points"] else "non"} &nbsp; '
                       f'ellipses: {"oui" if ui["ellipses"] else "non"}')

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
    ap.add_argument('--debug', action='store_true', help='ecrit des CSV de debug')
    args = ap.parse_args()

    q = queue.Queue()
    stop = threading.Event()
    record = [] if args.record else None

    if args.replay:
        src = threading.Thread(target=replay_source, args=(args.replay, q, stop), daemon=True)
    else:
        src = threading.Thread(target=serial_source, args=(q, stop, record), daemon=True)
    src.start()

    dbg = DebugLogger() if args.debug else None
    try:
        run_gui(q, stop, Tracker(), dbg=dbg, recording=args.record,
                mode='replay' if args.replay else 'live')
    finally:
        stop.set()
        if dbg is not None:
            dbg.close()
        time.sleep(0.3)
        if record:
            name = time.strftime('session_%Y%m%d_%H%M%S.pkl')
            with open(name, 'wb') as f:
                pickle.dump(record, f)
            print(f'[REC] {len(record)} trames -> {name}')


if __name__ == '__main__':
    main()
