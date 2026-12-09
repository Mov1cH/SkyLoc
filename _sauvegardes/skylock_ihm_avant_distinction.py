"""
SkyLock IHM — Radar TI AWR1843BOOST + caméra (iPhone via webcam virtuelle)

- Configure le radar (port CLI) avec un fichier .cfg, lit les trames TLV (port DATA)
  de la démo mmWave « out-of-box » (SDK 3.x).
- Affiche les points détectés en vue de dessus + le profil en distance.
- Affiche le flux caméra avec les points radar projetés dessus (projection approchée,
  en attendant une vraie calibration radar-caméra).
- Détection IA avec deux modèles YOLO en parallèle :
    humains -> modèle standard (yolo11n.pt, classe person) -> cadre VERT
    drones  -> modèle entraîné sur le dataset de 100 images (best.pt) -> cadre ROUGE
- Enregistre la vidéo brute + les points radar horodatés (CSV) pour constituer un dataset.
- Mode simulation pour tester l'IHM sans matériel.
"""
import sys
import os
import csv
import math
import time
import struct
from datetime import datetime

import numpy as np
import cv2
import serial
import serial.tools.list_ports
from PySide6 import QtCore, QtGui, QtWidgets
import pyqtgraph as pg

# --------------------------------------------------------------------------------------
# Parsing des trames de la démo mmWave (SDK 3.x, xwr18xx)
# --------------------------------------------------------------------------------------
MAGIC = b"\x02\x01\x04\x03\x06\x05\x08\x07"
HEADER_LEN = 40
TLV_DETECTED_POINTS = 1
TLV_RANGE_PROFILE = 2
TLV_SIDE_INFO = 7


def parse_frame(packet: bytes) -> dict:
    """Décode une trame complète (commence par le magic word)."""
    (_version, _total_len, _platform, frame_num, _cycles,
     num_obj, num_tlv, _subframe) = struct.unpack_from("<8I", packet, 8)
    idx = HEADER_LEN
    points = np.zeros((0, 4), np.float32)
    snr = None
    range_profile = None
    for _ in range(num_tlv):
        if idx + 8 > len(packet):
            break
        tlv_type, tlv_len = struct.unpack_from("<2I", packet, idx)
        idx += 8
        payload = packet[idx: idx + tlv_len]
        if tlv_type == TLV_DETECTED_POINTS and num_obj:
            # x, y, z, vitesse radiale (float32)
            points = np.frombuffer(payload[: num_obj * 16], dtype="<f4").reshape(-1, 4).copy()
        elif tlv_type == TLV_SIDE_INFO and num_obj:
            # snr, bruit (int16, pas de 0.1 dB)
            side = np.frombuffer(payload[: num_obj * 4], dtype="<i2").reshape(-1, 2)
            snr = side[:, 0].astype(np.float32) * 0.1
        elif tlv_type == TLV_RANGE_PROFILE:
            # log2 magnitude Q9 -> dB
            raw = np.frombuffer(payload[: (len(payload) // 2) * 2], dtype="<u2")
            range_profile = raw.astype(np.float32) / 512.0 * 20 * math.log10(2)
        idx += tlv_len
    return {"frame": frame_num, "points": points, "snr": snr, "range_profile": range_profile}


def range_resolution_from_cfg(lines):
    """Calcule la taille d'une case distance (m) à partir du profileCfg."""
    for line in lines:
        parts = line.split()
        if parts and parts[0] == "profileCfg" and len(parts) >= 12:
            slope = float(parts[8]) * 1e12          # MHz/us -> Hz/s
            n_adc = int(parts[10])
            fs = float(parts[11]) * 1e3              # ksps -> sps
            n_fft = 1 << (n_adc - 1).bit_length()
            return 3e8 * fs / (2 * slope * n_fft)
    return None


# --------------------------------------------------------------------------------------
# Threads d'acquisition
# --------------------------------------------------------------------------------------
class RadarWorker(QtCore.QObject):
    frame_ready = QtCore.Signal(dict)
    log = QtCore.Signal(str)
    stopped = QtCore.Signal()

    def __init__(self, cli_port, data_port, cfg_lines):
        super().__init__()
        self.cli_port = cli_port
        self.data_port = data_port
        self.cfg_lines = cfg_lines
        self._running = False

    def stop(self):
        self._running = False

    def _send_cfg(self, cli):
        for line in self.cfg_lines:
            cli.reset_input_buffer()
            cli.write((line + "\n").encode())
            resp = b""
            t0 = time.time()
            while time.time() - t0 < 1.0:
                resp += cli.read(cli.in_waiting or 1)
                if b"Done" in resp or b"Error" in resp or b"not recognized" in resp:
                    break
            status = "OK" if b"Done" in resp else ("ERREUR" if resp else "pas de réponse")
            self.log.emit(f"[CLI] {line}  ->  {status}")
            if b"Error" in resp or b"not recognized" in resp:
                self.log.emit("   " + resp.decode(errors="ignore").strip().replace("\n", " "))

    @QtCore.Slot()
    def run(self):
        try:
            cli = serial.Serial(self.cli_port, 115200, timeout=0.2)
            data = serial.Serial(self.data_port, 921600, timeout=0.05)
        except serial.SerialException as e:
            self.log.emit(f"Impossible d'ouvrir les ports série : {e}")
            self.stopped.emit()
            return
        self._running = True
        data.reset_input_buffer()
        if self.cfg_lines:
            self._send_cfg(cli)
        self.log.emit("Radar démarré, lecture des trames…")
        buf = bytearray()
        while self._running:
            try:
                chunk = data.read(4096)
            except serial.SerialException as e:
                self.log.emit(f"Erreur lecture port DATA : {e}")
                break
            if chunk:
                buf += chunk
            while True:
                i = buf.find(MAGIC)
                if i < 0:
                    if len(buf) > 7:
                        del buf[:-7]
                    break
                if i > 0:
                    del buf[:i]
                if len(buf) < HEADER_LEN:
                    break
                total = struct.unpack_from("<I", buf, 12)[0]
                if total < HEADER_LEN or total > 200_000:
                    del buf[:8]
                    continue
                if len(buf) < total:
                    break
                packet = bytes(buf[:total])
                del buf[:total]
                try:
                    fr = parse_frame(packet)
                except Exception as e:  # trame corrompue
                    self.log.emit(f"Trame ignorée : {e}")
                    continue
                fr["t"] = time.time()
                self.frame_ready.emit(fr)
        try:
            cli.write(b"sensorStop\n")
            time.sleep(0.1)
        except serial.SerialException:
            pass
        cli.close()
        data.close()
        self.log.emit("Radar arrêté.")
        self.stopped.emit()


class SimRadarWorker(QtCore.QObject):
    """Génère un faux drone qui tourne + un peu de bruit, pour tester l'IHM."""
    frame_ready = QtCore.Signal(dict)
    log = QtCore.Signal(str)
    stopped = QtCore.Signal()

    def __init__(self):
        super().__init__()
        self._running = False

    def stop(self):
        self._running = False

    @QtCore.Slot()
    def run(self):
        self._running = True
        self.log.emit("Mode simulation radar démarré.")
        n = 0
        rng = np.random.default_rng()
        while self._running:
            t = n * 0.1
            r, th = 20 + 8 * math.sin(t * 0.3), math.radians(30 * math.sin(t * 0.5))
            x, y, z = r * math.sin(th), r * math.cos(th), 4 + math.sin(t)
            v = -2.4 * math.cos(t * 0.3)
            drone = np.array([[x, y, z, v]] * 3, np.float32) + rng.normal(0, 0.15, (3, 4)).astype(np.float32)
            clutter = np.column_stack([rng.uniform(-15, 15, 6), rng.uniform(2, 45, 6),
                                       rng.uniform(-1, 1, 6), rng.normal(0, 0.05, 6)]).astype(np.float32)
            pts = np.vstack([drone, clutter])
            snr = np.concatenate([rng.uniform(15, 25, 3), rng.uniform(5, 12, 6)]).astype(np.float32)
            prof = 40 + rng.normal(0, 2, 256).astype(np.float32)
            prof[int(r / 0.2)] += 25
            self.frame_ready.emit({"frame": n, "points": pts, "snr": snr,
                                   "range_profile": prof, "t": time.time()})
            n += 1
            time.sleep(0.1)
        self.log.emit("Simulation arrêtée.")
        self.stopped.emit()


IS_WIN = sys.platform.startswith("win")
CAM_BACKENDS = ([("DirectShow", cv2.CAP_DSHOW), ("MediaFoundation", cv2.CAP_MSMF), ("auto", cv2.CAP_ANY)]
                if IS_WIN else [("auto", cv2.CAP_ANY)])


def _first_frame(cap, timeout=3.0):
    """Attend une première image. Renvoie (image, statut)."""
    t0 = time.time()
    got_black = False
    while time.time() - t0 < timeout:
        ok, frame = cap.read()
        if ok and frame is not None and frame.size:
            if frame.max() > 8:
                return frame, "ok"
            got_black = True  # la caméra virtuelle envoie souvent du noir au démarrage
        time.sleep(0.05)
    return None, ("images noires uniquement" if got_black else "aucune image")


def open_camera(source, width, height, log=None):
    """Essaie plusieurs backends et résolutions. Renvoie (cap, description) ou (None, raisons)."""
    if not isinstance(source, int):  # URL de flux ou fichier
        cap = cv2.VideoCapture(source)
        if cap.isOpened():
            frame, st = _first_frame(cap, 5.0)
            if frame is not None:
                return cap, f"flux {frame.shape[1]}×{frame.shape[0]}"
            cap.release()
            return None, f"flux ouvert mais {st}"
        return None, "flux impossible à ouvrir"

    reasons = []
    for name, backend in CAM_BACKENDS:
        # d'abord la résolution demandée, puis la résolution par défaut de la caméra
        for res in [(width, height), None]:
            cap = cv2.VideoCapture(source, backend)
            if not cap.isOpened():
                cap.release()
                reasons.append(f"{name} : ne s'ouvre pas")
                break
            if res:
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, res[0])
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, res[1])
            frame, st = _first_frame(cap)
            label = f"{res[0]}×{res[1]}" if res else "résolution par défaut"
            if frame is not None:
                if res is None and log:
                    log(f"   La résolution {width}×{height} n'est pas acceptée, "
                        f"utilisation de {frame.shape[1]}×{frame.shape[0]}.")
                return cap, f"{frame.shape[1]}×{frame.shape[0]} via {name}"
            reasons.append(f"{name} {label} : {st}")
            if log:
                log(f"   Essai {name} {label} : {st}")
            cap.release()
    return None, " ; ".join(reasons)


def camera_names():
    """Noms des caméras DirectShow, dans l'ordre des index (Windows, si pygrabber est installé)."""
    if not IS_WIN:
        return []
    try:
        from pygrabber.dshow_graph import FilterGraph
        return FilterGraph().get_input_devices()
    except Exception:
        return []


class CameraWorker(QtCore.QObject):
    frame_ready = QtCore.Signal(object, float)
    log = QtCore.Signal(str)
    stopped = QtCore.Signal()

    def __init__(self, source, width, height):
        super().__init__()
        self.source = source
        self.width = width
        self.height = height
        self._running = False

    def stop(self):
        self._running = False

    @QtCore.Slot()
    def run(self):
        self.log.emit(f"Ouverture de la caméra « {self.source} »…")
        cap, info = open_camera(self.source, self.width, self.height, self.log.emit)
        if cap is None:
            self.log.emit(f"Impossible d'obtenir des images de la caméra « {self.source} ».")
            self.log.emit("   Détail : " + info)
            self.log.emit("   Vérifie que Camo est ouvert, que l'iPhone est connecté dans Camo, "
                          "qu'aucune autre appli (Teams, Zoom, navigateur…) n'utilise la caméra, "
                          "puis essaie un autre index ou « Détecter les caméras ».")
            self.stopped.emit()
            return
        self.log.emit(f"Caméra ouverte : {info}")
        self._running = True
        fails = 0
        while self._running:
            ok, frame = cap.read()
            if not ok:
                fails += 1
                if fails > 100:
                    self.log.emit("La caméra ne renvoie plus d'images.")
                    break
                time.sleep(0.01)
                continue
            fails = 0
            self.frame_ready.emit(frame, time.time())
        cap.release()
        self.log.emit("Caméra arrêtée.")
        self.stopped.emit()


HERE = os.path.dirname(os.path.abspath(__file__))


def model_folders():
    """Dossiers où l'on range les modèles, par ordre de préférence."""
    folders = [os.path.join(HERE, "modeles")]
    if os.environ.get("LOCALAPPDATA"):
        folders.append(os.path.join(os.environ["LOCALAPPDATA"], "SkyLock", "modeles"))
    folders.append(os.path.join(os.path.expanduser("~"), "skylock_modeles"))
    return folders


def _writable(folder):
    try:
        os.makedirs(folder, exist_ok=True)
        test = os.path.join(folder, ".test_ecriture")
        with open(test, "w") as fh:
            fh.write("ok")
        os.remove(test)
        return True
    except OSError:
        return False


def find_model(name):
    """Chemin d'un modèle déjà présent : chemin donné, à côté du script, ou dans un dossier « modeles »."""
    candidates = [name, os.path.join(HERE, name)] + [os.path.join(f, name) for f in model_folders()]
    for c in candidates:
        if os.path.isfile(c) and os.path.getsize(c) > 1_000_000:
            return c
    return None


def _inside(a, b):
    """Part de la boîte a qui se trouve dans la boîte b (0 à 1)."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    area = (a[2] - a[0]) * (a[3] - a[1])
    return ix * iy / area if area > 0 else 0.0


def resolve_conflicts(dets, drone_class="drone", person_class="person", thr=0.5):
    """Un « humain » posé sur un drone : le modèle drone, spécialisé, l'emporte.

    YOLO standard prend parfois un drone (ou un morceau de drone) pour une personne : son cadre
    est alors en grande partie dans celui du drone, et on le retire. Une personne qui tient un
    drone garde son cadre vert, car son cadre à elle est bien plus grand que celui du drone.
    """
    drones = [d for d in dets if d[0] == drone_class]
    out = []
    for d in dets:
        if d[0] == person_class and any(_inside(d[2:6], k[2:6]) >= thr for k in drones):
            continue
        out.append(d)
    return out


class DetectorWorker(QtCore.QObject):
    """Détection YOLO dans son propre thread : traite toujours l'image la plus récente
    (les images intermédiaires sont sautées si le calcul est plus lent que la caméra).

    Plusieurs modèles tournent l'un après l'autre sur chaque image, chacun avec ses classes et
    son seuil : par exemple yolo11n.pt pour « person » et best.pt pour « drone ».
    """
    detections = QtCore.Signal(list, float, float)   # [(classe, conf, x1, y1, x2, y2)], t image, ms
    log = QtCore.Signal(str)
    stopped = QtCore.Signal()

    def __init__(self, specs):
        """specs : liste de dicts {"model": chemin, "classes": [noms], "conf": seuil, "key": nom court}."""
        super().__init__()
        self.specs = [dict(s, classes=[c.strip().lower() for c in s["classes"] if c.strip()]) for s in specs]
        self._running = False
        self._lock = QtCore.QMutex()
        self._frame = None
        self._t = 0.0

    def stop(self):
        self._running = False

    def set_conf(self, key, conf):
        for s in self.specs:
            if s["key"] == key:
                s["conf"] = conf

    def submit(self, frame, t):
        with QtCore.QMutexLocker(self._lock):
            self._frame, self._t = frame, t

    def _load(self, YOLO, spec):
        path = find_model(spec["model"])
        if path is None:
            if spec["model"].lower().startswith("best"):
                self.log.emit(f"Modèle {spec['model']} introuvable : place best.pt à côté de skylock_ihm.py "
                              "(ou entraîne-le avec entrainer_drone.py).")
                return None
            path = self._download(spec["model"])
            if path is None:
                return None
        self.log.emit(f"Chargement du modèle {os.path.basename(path)}…")
        try:
            model = YOLO(path)
        except Exception as e:
            self.log.emit(f"Impossible de charger {spec['model']} : {e}")
            return None
        names = {i: n.lower() for i, n in model.names.items()}
        wanted = [i for i, n in names.items() if n in spec["classes"]] if spec["classes"] else None
        if spec["classes"] and not wanted:
            self.log.emit(f"Le modèle {spec['model']} ne connaît pas {spec['classes']}. "
                          f"Ses classes : {', '.join(list(names.values())[:12])}…")
            return None
        return model, names, wanted

    def _download(self, name):
        """Télécharge un modèle standard (yolo11n.pt, yolo11m.pt…) dans un dossier où l'on peut écrire.

        Sans ça, ultralytics l'écrit dans le dossier courant : si ce dossier est protégé
        (OneDrive, Windows Defender « accès contrôlé aux dossiers », zip non décompressé…),
        curl échoue avec l'erreur 23 (« écriture impossible »).
        """
        url = f"https://github.com/ultralytics/assets/releases/download/v8.4.0/{name}"
        folders = model_folders()
        folder = next((f for f in folders if _writable(f)), None)
        if folder is None:
            self.log.emit("Aucun dossier où enregistrer le modèle (droits d'écriture refusés partout). "
                          f"Télécharge-le avec ton navigateur : {url}  et mets-le à côté de skylock_ihm.py.")
            return None
        dest = os.path.join(folder, name)
        self.log.emit(f"Téléchargement de {name} dans {folder} (une seule fois)…")
        try:
            from ultralytics.utils.downloads import attempt_download_asset
            attempt_download_asset(dest)
        except Exception as e:
            self.log.emit(f"Échec du téléchargement : {e}")
        if os.path.exists(dest) and os.path.getsize(dest) > 1_000_000:
            return dest
        try:
            if os.path.exists(dest):
                os.remove(dest)  # fichier incomplet
        except OSError:
            pass
        self.log.emit(f"Impossible de télécharger {name}. Solution : ouvre ce lien dans ton navigateur, "
                      f"{url} , puis mets le fichier à côté de skylock_ihm.py ou dans {folder}. "
                      "Vérifie aussi qu'il reste de la place sur le disque.")
        return None

    @QtCore.Slot()
    def run(self):
        try:
            from ultralytics import YOLO
            import torch
            device = 0 if torch.cuda.is_available() else "cpu"
        except ImportError:
            self.log.emit("La bibliothèque « ultralytics » n'est pas installée : "
                          "tape  py -m pip install ultralytics  puis relance l'IHM.")
            self.stopped.emit()
            return
        loaded = []
        for spec in self.specs:
            m = self._load(YOLO, spec)
            if m is None:
                self.stopped.emit()
                return
            loaded.append((spec, *m))
        shown = " + ".join(f"{s['model']} ({', '.join(names[i] for i in wanted) if wanted else 'toutes'})"
                           for s, _, names, wanted in loaded)
        self.log.emit(f"Détection active ({'GPU' if device == 0 else 'CPU'}) — {shown}")
        self._running = True
        while self._running:
            with QtCore.QMutexLocker(self._lock):
                frame, t = self._frame, self._t
                self._frame = None
            if frame is None:
                time.sleep(0.005)
                continue
            t0 = time.time()
            dets = []
            try:
                for spec, model, names, wanted in loaded:
                    res = model.predict(frame, conf=spec["conf"], classes=wanted, device=device, verbose=False)[0]
                    if res.boxes is not None and len(res.boxes):
                        xyxy = res.boxes.xyxy.cpu().numpy()
                        confs = res.boxes.conf.cpu().numpy()
                        cls = res.boxes.cls.cpu().numpy().astype(int)
                        for (x1, y1, x2, y2), c, k in zip(xyxy, confs, cls):
                            dets.append((names[k], float(c), float(x1), float(y1), float(x2), float(y2)))
            except Exception as e:
                self.log.emit(f"Erreur de détection : {e}")
                break
            self.detections.emit(resolve_conflicts(dets), t, (time.time() - t0) * 1000)
        self.log.emit("Détection arrêtée.")
        self.stopped.emit()


CLASS_FR = {"person": "humain", "drone": "drone", "bird": "oiseau", "airplane": "avion"}
# Couleurs des cadres (BGR pour OpenCV) et couleur du texte sur l'étiquette
CLASS_COLOR = {"person": ((60, 200, 60), (0, 0, 0)),       # vert, texte noir
               "drone": ((40, 40, 230), (255, 255, 255))}  # rouge, texte blanc
OTHER_COLOR = ((200, 200, 200), (0, 0, 0))


def draw_detection(disp, name, conf, box, extra="", scale=1):
    """Cadre + étiquette « humain 0.87 » (vert) ou « drone 0.62 » (rouge)."""
    color, text_color = CLASS_COLOR.get(name, OTHER_COLOR)
    x1, y1, x2, y2 = (int(c) for c in box)
    # un drone lointain fait quelques pixels : on agrandit un peu son cadre pour qu'il se voie
    if name == "drone":
        pad = max(0, (24 * scale - min(x2 - x1, y2 - y1)) // 2)
        x1, y1, x2, y2 = x1 - pad, y1 - pad, x2 + pad, y2 + pad
    cv2.rectangle(disp, (x1, y1), (x2, y2), color, (3 if name == "drone" else 2) * scale)
    label = f"{CLASS_FR.get(name, name)} {conf:.2f}{extra}"
    fs = 0.6 * scale
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, scale)
    y_txt = max(th + 6, y1 - 4)
    x_txt = min(max(0, x1), max(0, disp.shape[1] - tw - 6))
    cv2.rectangle(disp, (x_txt, y_txt - th - 6), (x_txt + tw + 6, y_txt + 4), color, -1)
    cv2.putText(disp, label, (x_txt + 3, y_txt), cv2.FONT_HERSHEY_SIMPLEX, fs, text_color, scale, cv2.LINE_AA)


def draw_alert_banner(disp, dets, scale=1):
    """Bandeau en bas de la vidéo (le haut, c'est le ciel : on ne le masque pas).
    Rouge si un drone est vu, vert s'il n'y a que des humains."""
    n_drone = sum(1 for d in dets if d[0] == "drone")
    n_person = sum(1 for d in dets if d[0] == "person")
    if n_drone:
        text, (color, text_color) = f"DRONE DETECTE ({n_drone})", CLASS_COLOR["drone"]
    elif n_person:
        text, (color, text_color) = f"{n_person} humain(s)", CLASS_COLOR["person"]
    else:
        return
    fs = 0.8 * scale
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, fs, 2 * scale)
    x = (disp.shape[1] - tw) // 2
    y0 = disp.shape[0] - th - 24
    cv2.rectangle(disp, (x - 12, y0), (x + tw + 12, y0 + th + 16), color, -1)
    cv2.putText(disp, text, (x, y0 + th + 8), cv2.FONT_HERSHEY_SIMPLEX, fs, text_color, 2 * scale, cv2.LINE_AA)


# --------------------------------------------------------------------------------------
# Fenêtre principale
# --------------------------------------------------------------------------------------
class MainWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("SkyLock — Radar + Caméra")
        self.resize(1500, 900)

        self.radar_thread = self.radar_worker = None
        self.cam_thread = self.cam_worker = None
        self.cfg_lines = []
        self.range_res = None
        self.last_points = np.zeros((0, 4), np.float32)
        self.last_snr = None
        self.last_radar_t = 0.0
        self.radar_count = self.cam_count = 0
        self.radar_fps = self.cam_fps = 0.0
        self.rec = None  # état d'enregistrement
        self.det_thread = self.det_worker = None
        self.last_dets, self.last_det_t, self.det_ms = [], 0.0, 0.0
        self.last_det_rx = 0.0  # heure de réception du dernier résultat IA
        self.det_count = self.det_fps = 0

        self._build_ui()
        self.refresh_ports()

        self.stats_timer = QtCore.QTimer(self, interval=1000, timeout=self._update_stats)
        self.stats_timer.start()

    # ---------------- UI ----------------
    def _build_ui(self):
        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        root = QtWidgets.QHBoxLayout(central)

        # Panneau de contrôle
        ctrl = QtWidgets.QVBoxLayout()
        ctrl_w = QtWidgets.QWidget()
        ctrl_w.setLayout(ctrl)
        scroll = QtWidgets.QScrollArea()
        scroll.setWidget(ctrl_w)
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        scroll.setFixedWidth(350)
        root.addWidget(scroll)

        # --- Radar
        g = QtWidgets.QGroupBox("Radar AWR1843BOOST")
        f = QtWidgets.QFormLayout(g)
        self.cli_combo = QtWidgets.QComboBox()
        self.data_combo = QtWidgets.QComboBox()
        btn_refresh = QtWidgets.QPushButton("Rafraîchir les ports")
        btn_refresh.clicked.connect(self.refresh_ports)
        self.cfg_edit = QtWidgets.QLineEdit()
        default_cfg = os.path.join(os.path.dirname(os.path.abspath(__file__)), "awr1843_drone.cfg")
        if os.path.exists(default_cfg):
            self.cfg_edit.setText(default_cfg)
        btn_cfg = QtWidgets.QPushButton("…")
        btn_cfg.setFixedWidth(30)
        btn_cfg.clicked.connect(self.browse_cfg)
        cfg_row = QtWidgets.QHBoxLayout()
        cfg_row.addWidget(self.cfg_edit)
        cfg_row.addWidget(btn_cfg)
        self.sim_check = QtWidgets.QCheckBox("Mode simulation (sans carte)")
        self.btn_radar = QtWidgets.QPushButton("Démarrer le radar")
        self.btn_radar.clicked.connect(self.toggle_radar)
        f.addRow("Port CLI", self.cli_combo)
        f.addRow("Port DATA", self.data_combo)
        f.addRow(btn_refresh)
        f.addRow("Fichier .cfg", cfg_row)
        f.addRow(self.sim_check)
        f.addRow(self.btn_radar)
        ctrl.addWidget(g)

        # --- Caméra
        g = QtWidgets.QGroupBox("Caméra (iPhone)")
        f = QtWidgets.QFormLayout(g)
        self.cam_source = QtWidgets.QComboBox()
        self.cam_source.setEditable(True)
        self.cam_source.addItems(["0", "1", "2"])
        self.cam_source.setToolTip("Index de webcam (Camo est souvent en 1) ou URL de flux, ex. rtsp://…")
        btn_scan = QtWidgets.QPushButton("Détecter les caméras")
        btn_scan.clicked.connect(self.scan_cameras)
        self.res_combo = QtWidgets.QComboBox()
        self.res_combo.addItems(["1280x720", "1920x1080", "3840x2160"])
        self.hfov_spin = QtWidgets.QDoubleSpinBox(minimum=10, maximum=150, value=70, suffix=" °")
        self.hfov_spin.setToolTip("Champ de vision horizontal de la caméra, pour la projection des points radar")
        self.overlay_check = QtWidgets.QCheckBox("Projeter les points radar")
        self.overlay_check.setChecked(True)
        self.flipx_check = QtWidgets.QCheckBox("Inverser l'axe X radar")
        self.btn_cam = QtWidgets.QPushButton("Démarrer la caméra")
        self.btn_cam.clicked.connect(self.toggle_camera)
        f.addRow("Source", self.cam_source)
        f.addRow(btn_scan)
        f.addRow("Résolution", self.res_combo)
        f.addRow("FOV horizontal", self.hfov_spin)
        f.addRow(self.overlay_check)
        f.addRow(self.flipx_check)
        f.addRow(self.btn_cam)
        ctrl.addWidget(g)

        # --- Filtres d'affichage
        g = QtWidgets.QGroupBox("Filtres d'affichage")
        f = QtWidgets.QFormLayout(g)
        self.min_speed = QtWidgets.QDoubleSpinBox(minimum=0, maximum=20, value=0.2, singleStep=0.1, suffix=" m/s")
        self.min_speed.setToolTip("Masque les points plus lents (fixes) — utile contre le clutter")
        self.min_snr = QtWidgets.QDoubleSpinBox(minimum=0, maximum=60, value=0, suffix=" dB")
        self.max_range = QtWidgets.QDoubleSpinBox(minimum=5, maximum=300, value=50, suffix=" m")
        self.max_range.valueChanged.connect(self._draw_rings)
        f.addRow("|v| min", self.min_speed)
        f.addRow("SNR min", self.min_snr)
        f.addRow("Distance max", self.max_range)
        ctrl.addWidget(g)

        # --- Détection IA
        g = QtWidgets.QGroupBox("Détection IA (YOLO)")
        f = QtWidgets.QFormLayout(g)
        # Humains : modèle standard COCO, classe person -> cadre vert
        self.person_check = QtWidgets.QCheckBox("Humains  (cadre vert)")
        self.person_check.setChecked(True)
        self.person_check.setStyleSheet("color:#2e7d32; font-weight:bold;")
        self.person_model = QtWidgets.QComboBox()
        self.person_model.setEditable(True)
        self.person_model.addItems(["yolo11n.pt", "yolo11s.pt", "yolo11m.pt"])
        self.person_model.setToolTip("Modèle standard (classe « person »). n = rapide (CPU), s/m = plus précis mais plus lent.")
        self.person_conf = QtWidgets.QDoubleSpinBox(minimum=0.05, maximum=0.95, value=0.50, singleStep=0.05)
        self.person_conf.valueChanged.connect(lambda v: self.det_worker and self.det_worker.set_conf("person", v))
        # Drones : modèle entraîné sur le dataset de 100 images -> cadre rouge
        self.drone_check = QtWidgets.QCheckBox("Drones  (cadre rouge)")
        self.drone_check.setChecked(True)
        self.drone_check.setStyleSheet("color:#c62828; font-weight:bold;")
        self.drone_model = QtWidgets.QComboBox()
        self.drone_model.setEditable(True)
        self.drone_model.addItems(["best.pt"])
        self.drone_model.setToolTip("Ton modèle entraîné sur le dataset de drones (best.pt, à côté de skylock_ihm.py).")
        self.drone_conf = QtWidgets.QDoubleSpinBox(minimum=0.05, maximum=0.95, value=0.35, singleStep=0.05)
        self.drone_conf.setToolTip("Plus bas = détecte des drones plus petits, mais plus de fausses alarmes.")
        self.drone_conf.valueChanged.connect(lambda v: self.det_worker and self.det_worker.set_conf("drone", v))
        self.btn_det = QtWidgets.QPushButton("Activer la détection")
        self.btn_det.clicked.connect(self.toggle_detection)
        f.addRow(self.person_check)
        f.addRow("Modèle", self.person_model)
        f.addRow("Confiance min", self.person_conf)
        f.addRow(self.drone_check)
        f.addRow("Modèle", self.drone_model)
        f.addRow("Confiance min", self.drone_conf)
        f.addRow(self.btn_det)
        ctrl.addWidget(g)

        # --- Enregistrement
        g = QtWidgets.QGroupBox("Enregistrement (dataset)")
        v = QtWidgets.QVBoxLayout(g)
        self.out_edit = QtWidgets.QLineEdit(os.path.join(os.path.expanduser("~"), "skylock_records"))
        self.btn_rec = QtWidgets.QPushButton("● Enregistrer")
        self.btn_rec.clicked.connect(self.toggle_record)
        v.addWidget(QtWidgets.QLabel("Dossier de sortie"))
        v.addWidget(self.out_edit)
        v.addWidget(self.btn_rec)
        ctrl.addWidget(g)

        self.log_box = QtWidgets.QPlainTextEdit(readOnly=True)
        self.log_box.setMaximumBlockCount(500)
        self.log_box.setMinimumHeight(160)
        ctrl.addWidget(QtWidgets.QLabel("Journal"))
        ctrl.addWidget(self.log_box, 1)

        # Zone d'affichage
        splitter = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        root.addWidget(splitter, 1)

        left = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        self.plot = pg.PlotWidget(title="Vue de dessus radar")
        self.plot.setAspectLocked(True)
        self.plot.showGrid(x=True, y=True, alpha=0.25)
        self.plot.setLabel("bottom", "x (m)")
        self.plot.setLabel("left", "y (m)")
        self.scatter = pg.ScatterPlotItem(size=11, pen=pg.mkPen("w", width=0.5))
        self.plot.addItem(self.scatter)
        self.ring_items = []
        self._draw_rings()
        left.addWidget(self.plot)

        self.rp_plot = pg.PlotWidget(title="Profil en distance")
        self.rp_plot.setLabel("left", "dB")
        self.rp_plot.setLabel("bottom", "distance (m)")
        self.rp_curve = self.rp_plot.plot(pen=pg.mkPen("#4fc3f7", width=1.5))
        left.addWidget(self.rp_plot)
        left.setSizes([600, 220])
        splitter.addWidget(left)

        self.video_label = QtWidgets.QLabel("Caméra arrêtée")
        self.video_label.setAlignment(QtCore.Qt.AlignCenter)
        self.video_label.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Ignored)
        self.video_label.setStyleSheet("background:#111; color:#888;")
        splitter.addWidget(self.video_label)
        splitter.setSizes([600, 700])

        self.status = self.statusBar()

    def _draw_rings(self):
        for it in self.ring_items:
            self.plot.removeItem(it)
        self.ring_items = []
        rmax = self.max_range.value()
        step = 5 if rmax <= 50 else (10 if rmax <= 120 else 25)
        th = np.radians(np.linspace(-60, 60, 121))
        pen = pg.mkPen((120, 120, 120), style=QtCore.Qt.DashLine)
        for r in np.arange(step, rmax + 0.1, step):
            it = pg.PlotCurveItem(r * np.sin(th), r * np.cos(th), pen=pen)
            self.plot.addItem(it)
            self.ring_items.append(it)
        for a in (-60, 60):
            it = pg.PlotCurveItem([0, rmax * math.sin(math.radians(a))],
                                  [0, rmax * math.cos(math.radians(a))], pen=pen)
            self.plot.addItem(it)
            self.ring_items.append(it)
        self.plot.setXRange(-rmax * 0.9, rmax * 0.9)
        self.plot.setYRange(0, rmax)

    def log(self, msg):
        self.log_box.appendPlainText(f"{datetime.now():%H:%M:%S}  {msg}")

    # ---------------- Ports / fichiers ----------------
    def refresh_ports(self):
        ports = list(serial.tools.list_ports.comports())
        self.cli_combo.clear()
        self.data_combo.clear()
        cli_idx = data_idx = -1
        for i, p in enumerate(ports):
            label = f"{p.device} — {p.description}"
            self.cli_combo.addItem(label, p.device)
            self.data_combo.addItem(label, p.device)
            d = p.description.lower()
            if "application/user" in d or "enhanced" in d:
                cli_idx = i
            if "auxiliary" in d or "standard" in d:
                data_idx = i
        if cli_idx >= 0:
            self.cli_combo.setCurrentIndex(cli_idx)
        if data_idx >= 0:
            self.data_combo.setCurrentIndex(data_idx)
        self.log(f"{len(ports)} port(s) série trouvé(s).")

    def browse_cfg(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Fichier de configuration radar", "", "Config (*.cfg);;Tous (*)")
        if path:
            self.cfg_edit.setText(path)

    def scan_cameras(self):
        if self.cam_worker:
            self.log("Arrête d'abord la caméra avant de relancer la détection.")
            return
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
        try:
            names = camera_names()
            if names:
                self.log("Caméras Windows : " + ", ".join(f"{i} = {n}" for i, n in enumerate(names)))
            items, preferred = [], -1
            backend = cv2.CAP_DSHOW if IS_WIN else cv2.CAP_ANY
            n_try = max(len(names), 6)
            for i in range(n_try):
                name = names[i] if i < len(names) else ""
                cap = cv2.VideoCapture(i, backend)
                if not cap.isOpened():
                    cap.release()
                    continue
                frame, st = _first_frame(cap, 2.0)
                cap.release()
                label = f"{i} — {name}" if name else str(i)
                label += "" if frame is not None else f" ({st})"
                items.append(label)
                if "camo" in name.lower() or "iphone" in name.lower():
                    preferred = len(items) - 1
            self.cam_source.clear()
            self.cam_source.addItems(items or ["0"])
            if preferred >= 0:
                self.cam_source.setCurrentIndex(preferred)
            self.log("Caméras détectées : " + (", ".join(items) if items else "aucune"))
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()

    # ---------------- Radar ----------------
    def toggle_radar(self):
        if self.radar_worker:
            self.radar_worker.stop()
            self.btn_radar.setEnabled(False)
            return
        if self.sim_check.isChecked():
            self.range_res = 0.2
            worker = SimRadarWorker()
        else:
            cli, data = self.cli_combo.currentData(), self.data_combo.currentData()
            if not cli or not data:
                self.log("Sélectionne les ports CLI et DATA.")
                return
            self.cfg_lines = []
            path = self.cfg_edit.text().strip()
            if path:
                try:
                    with open(path, encoding="utf-8", errors="ignore") as fh:
                        self.cfg_lines = [l.strip() for l in fh if l.strip() and not l.strip().startswith("%")]
                except OSError as e:
                    self.log(f"Lecture du .cfg impossible : {e}")
                    return
            else:
                self.log("Aucun .cfg : on suppose le radar déjà configuré.")
            self.range_res = range_resolution_from_cfg(self.cfg_lines)
            worker = RadarWorker(cli, data, self.cfg_lines)
        self._start_worker(worker, "radar")
        self.btn_radar.setText("Arrêter le radar")

    def _start_worker(self, worker, kind):
        thread = QtCore.QThread(self)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.log.connect(self.log)
        worker.stopped.connect(thread.quit)
        if kind == "radar":
            worker.frame_ready.connect(self.on_radar_frame)
            worker.stopped.connect(self._radar_stopped)
            self.radar_worker, self.radar_thread = worker, thread
        elif kind == "detector":
            worker.detections.connect(self.on_detections)
            worker.stopped.connect(self._detector_stopped)
            self.det_worker, self.det_thread = worker, thread
        else:
            worker.frame_ready.connect(self.on_camera_frame)
            worker.stopped.connect(self._camera_stopped)
            self.cam_worker, self.cam_thread = worker, thread
        thread.start()

    def _radar_stopped(self):
        if self.radar_thread:
            self.radar_thread.wait(2000)
        self.radar_worker = self.radar_thread = None
        self.btn_radar.setText("Démarrer le radar")
        self.btn_radar.setEnabled(True)

    def _filter(self, pts, snr):
        if len(pts) == 0:
            return pts, snr
        mask = np.abs(pts[:, 3]) >= self.min_speed.value()
        mask &= np.linalg.norm(pts[:, :3], axis=1) <= self.max_range.value()
        has_snr = snr is not None and len(snr) == len(pts)
        if has_snr:
            mask &= snr >= self.min_snr.value()
        return pts[mask], (snr[mask] if has_snr else None)

    @QtCore.Slot(dict)
    def on_radar_frame(self, fr):
        self.radar_count += 1
        pts, snr = self._filter(fr["points"], fr["snr"])
        self.last_points, self.last_snr, self.last_radar_t = pts, snr, fr["t"]

        brushes = []
        for v in pts[:, 3]:
            if v < -0.1:
                brushes.append(pg.mkBrush(239, 83, 80))    # s'approche
            elif v > 0.1:
                brushes.append(pg.mkBrush(66, 165, 245))   # s'éloigne
            else:
                brushes.append(pg.mkBrush(170, 170, 170))  # quasi fixe
        self.scatter.setData(x=pts[:, 0], y=pts[:, 1], brush=brushes)

        rp = fr["range_profile"]
        if rp is not None and len(rp):
            x = np.arange(len(rp)) * (self.range_res or 1.0)
            self.rp_curve.setData(x, rp)
            self.rp_plot.setLabel("bottom", "distance (m)" if self.range_res else "case distance")

        if self.rec:
            for i, p in enumerate(fr["points"]):
                s = fr["snr"][i] if fr["snr"] is not None and i < len(fr["snr"]) else ""
                self.rec["radar_csv"].writerow([f"{fr['t']:.4f}", fr["frame"], *[f"{c:.3f}" for c in p], s])

    # ---------------- Caméra ----------------
    def toggle_camera(self):
        if self.cam_worker:
            self.cam_worker.stop()
            self.btn_cam.setEnabled(False)
            return
        src_text = self.cam_source.currentText().strip()
        first = src_text.split(" ")[0] if src_text else "0"
        source = int(first) if first.isdigit() else src_text
        w, h = (int(v) for v in self.res_combo.currentText().split("x"))
        self._start_worker(CameraWorker(source, w, h), "camera")
        self.btn_cam.setText("Arrêter la caméra")

    def _camera_stopped(self):
        if self.cam_thread:
            self.cam_thread.wait(2000)
        self.cam_worker = self.cam_thread = None
        self.btn_cam.setText("Démarrer la caméra")
        self.btn_cam.setEnabled(True)
        self.video_label.setText("Caméra arrêtée")

    # ---------------- Détection IA ----------------
    def toggle_detection(self):
        if self.det_worker:
            self.det_worker.stop()
            self.btn_det.setEnabled(False)
            return
        specs = []
        if self.person_check.isChecked():
            specs.append({"key": "person", "model": self.person_model.currentText().strip(),
                          "classes": ["person"], "conf": self.person_conf.value()})
        if self.drone_check.isChecked():
            specs.append({"key": "drone", "model": self.drone_model.currentText().strip(),
                          "classes": ["drone"], "conf": self.drone_conf.value()})
        if not specs:
            self.log("Coche au moins « Humains » ou « Drones ».")
            return
        worker = DetectorWorker(specs)
        self._start_worker(worker, "detector")
        self.btn_det.setText("Désactiver la détection")

    def _detector_stopped(self):
        if self.det_thread:
            self.det_thread.wait(3000)
        self.det_worker = self.det_thread = None
        self.last_dets = []
        self.last_det_rx = 0.0
        self.btn_det.setText("Activer la détection")
        self.btn_det.setEnabled(True)

    @QtCore.Slot(list, float, float)
    def on_detections(self, dets, t, ms):
        self.det_count += 1
        self.det_ms = ms
        self.last_dets, self.last_det_t = dets, t
        self.last_det_rx = time.time()
        if self.rec:
            for (name, conf, x1, y1, x2, y2) in dets:
                self.rec["det_csv"].writerow([f"{t:.4f}", name, f"{conf:.3f}",
                                              f"{x1:.1f}", f"{y1:.1f}", f"{x2:.1f}", f"{y2:.1f}"])

    def _dets_fresh(self):
        """Les derniers résultats IA sont-ils encore à afficher ?

        On compte depuis l'arrivée du résultat (et non depuis la prise de l'image) : sur un PC
        sans carte NVIDIA, une analyse peut durer plus d'une demi-seconde, surtout avec yolo11m.
        """
        keep = max(1.0, 3 * self.det_ms / 1000)
        return time.time() - self.last_det_rx < keep

    def _draw_ai_state(self, disp, scale):
        """Petit texte en bas à gauche : l'IA est-elle chargée et rapide ?"""
        if not self.det_worker:
            return
        if self.last_det_rx == 0.0:
            txt, color = "IA : chargement des modeles...", (0, 200, 255)
        else:
            txt, color = f"IA active : {self.det_ms:.0f} ms / image", (200, 200, 200)
        y = disp.shape[0] - 10 * scale
        cv2.putText(disp, txt, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5 * scale, (0, 0, 0), 3 * scale, cv2.LINE_AA)
        cv2.putText(disp, txt, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5 * scale, color, scale, cv2.LINE_AA)

    def _radar_in_box(self, box, u, v, valid):
        """Points radar projetés dans la boîte (élargie de 25 %) → (distance min, vitesse moyenne)."""
        if u is None:
            return None
        x1, y1, x2, y2 = box
        mx, my = 0.25 * (x2 - x1), 0.25 * (y2 - y1)
        inside = valid & (u >= x1 - mx) & (u <= x2 + mx) & (v >= y1 - my) & (v <= y2 + my)
        if not inside.any():
            return None
        pts = self.last_points[inside]
        return float(np.linalg.norm(pts[:, :3], axis=1).min()), float(pts[:, 3].mean())

    def _draw_detections(self, disp, u, v, valid, scale):
        # les humains d'abord, pour que les cadres rouges des drones restent visibles par-dessus
        for (name, conf, x1, y1, x2, y2) in sorted(self.last_dets, key=lambda d: d[0] == "drone"):
            radar = self._radar_in_box((x1, y1, x2, y2), u, v, valid)
            extra = f" | {radar[0]:.1f} m {radar[1]:+.1f} m/s" if radar else ""
            draw_detection(disp, name, conf, (x1, y1, x2, y2), extra, scale)
        draw_alert_banner(disp, self.last_dets, scale)

    def _project(self, pts, w, h):
        """Projection pinhole simple : caméra supposée au même endroit et orientée comme le radar."""
        fx = (w / 2) / math.tan(math.radians(self.hfov_spin.value()) / 2)
        x = -pts[:, 0] if self.flipx_check.isChecked() else pts[:, 0]
        y, z = pts[:, 1], pts[:, 2]
        valid = y > 0.3
        ys = np.where(valid, y, 1.0)
        u = w / 2 + fx * x / ys
        v = h / 2 - fx * z / ys
        return u, v, valid

    @QtCore.Slot(object, float)
    def on_camera_frame(self, frame, t):
        self.cam_count += 1
        if self.rec:
            self._record_frame(frame, t)

        if self.det_worker:
            self.det_worker.submit(frame, t)

        disp = frame.copy()
        h, w = disp.shape[:2]
        scale = max(1, w // 960)
        radar_ok = time.time() - self.last_radar_t < 0.5 and len(self.last_points)
        u = v = valid = None
        if radar_ok:
            u, v, valid = self._project(self.last_points, w, h)
        if self.det_worker and self.last_dets and self._dets_fresh():
            self._draw_detections(disp, u, v, valid, scale)
        if self.overlay_check.isChecked() and radar_ok:
            labelled = []
            for i in np.where(valid)[0]:
                if 0 <= u[i] < w and 0 <= v[i] < h:
                    p = self.last_points[i]
                    color = (80, 83, 239) if p[3] < -0.1 else ((245, 165, 66) if p[3] > 0.1 else (170, 170, 170))
                    c = (int(u[i]), int(v[i]))
                    cv2.circle(disp, c, 14 * scale, color, 2 * scale)
                    # une seule étiquette par groupe de points proches
                    if any(abs(c[0] - a) < 40 * scale and abs(c[1] - b) < 20 * scale for a, b in labelled):
                        continue
                    labelled.append(c)
                    r = float(np.linalg.norm(p[:3]))
                    cv2.putText(disp, f"{r:.1f}m {p[3]:+.1f}m/s", (c[0] + 16 * scale, c[1]),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5 * scale, color, scale, cv2.LINE_AA)
        self._draw_ai_state(disp, scale)
        if self.rec:
            cv2.circle(disp, (30, 30), 12, (0, 0, 255), -1)

        rgb = cv2.cvtColor(disp, cv2.COLOR_BGR2RGB)
        img = QtGui.QImage(rgb.data, w, h, 3 * w, QtGui.QImage.Format_RGB888).copy()
        pix = QtGui.QPixmap.fromImage(img).scaled(self.video_label.size(), QtCore.Qt.KeepAspectRatio,
                                                  QtCore.Qt.SmoothTransformation)
        self.video_label.setPixmap(pix)

    # ---------------- Enregistrement ----------------
    def toggle_record(self):
        if self.rec:
            self._stop_record()
            return
        folder = os.path.join(self.out_edit.text().strip(), datetime.now().strftime("session_%Y%m%d_%H%M%S"))
        try:
            os.makedirs(folder, exist_ok=True)
        except OSError as e:
            self.log(f"Dossier impossible à créer : {e}")
            return
        radar_f = open(os.path.join(folder, "radar_points.csv"), "w", newline="")
        frames_f = open(os.path.join(folder, "video_frames.csv"), "w", newline="")
        radar_csv, frames_csv = csv.writer(radar_f), csv.writer(frames_f)
        radar_csv.writerow(["t_unix", "radar_frame", "x", "y", "z", "v", "snr_db"])
        frames_csv.writerow(["frame_index", "t_unix"])
        det_f = open(os.path.join(folder, "detections.csv"), "w", newline="")
        det_csv = csv.writer(det_f)
        det_csv.writerow(["t_unix_image", "classe", "confiance", "x1", "y1", "x2", "y2"])
        if self.cfg_lines:
            with open(os.path.join(folder, "radar_config.cfg"), "w") as fh:
                fh.write("\n".join(self.cfg_lines))
        self.rec = {"folder": folder, "radar_f": radar_f, "frames_f": frames_f,
                    "radar_csv": radar_csv, "frames_csv": frames_csv, "writer": None, "n": 0,
                    "det_f": det_f, "det_csv": det_csv}
        self.btn_rec.setText("■ Arrêter l'enregistrement")
        self.log(f"Enregistrement dans {folder}")

    def _record_frame(self, frame, t):
        if self.rec["writer"] is None:
            h, w = frame.shape[:2]
            path = os.path.join(self.rec["folder"], "video.mp4")
            self.rec["writer"] = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 30, (w, h))
        self.rec["writer"].write(frame)
        self.rec["frames_csv"].writerow([self.rec["n"], f"{t:.4f}"])
        self.rec["n"] += 1

    def _stop_record(self):
        rec, self.rec = self.rec, None
        if rec["writer"] is not None:
            rec["writer"].release()
        rec["radar_f"].close()
        rec["frames_f"].close()
        rec["det_f"].close()
        self.btn_rec.setText("● Enregistrer")
        self.log(f"Enregistrement terminé ({rec['n']} images vidéo).")

    # ---------------- Divers ----------------
    def _update_stats(self):
        self.radar_fps, self.cam_fps, self.det_fps = self.radar_count, self.cam_count, self.det_count
        self.radar_count = self.cam_count = self.det_count = 0
        det_txt = ""
        if self.det_worker:
            dets = self.last_dets if self._dets_fresh() else []
            n_p = sum(1 for d in dets if d[0] == "person")
            n_d = sum(1 for d in dets if d[0] == "drone")
            det_txt = (f"   |   IA : {self.det_fps} img/s ({self.det_ms:.0f} ms), "
                       f"{n_p} humain(s), {n_d} drone(s)")
        if time.time() - self.last_radar_t > 1.0 and len(self.last_points):
            self.last_points = np.zeros((0, 4), np.float32)
            self.scatter.setData([], [])
        self.status.showMessage(
            f"Radar : {self.radar_fps} trames/s   |   Caméra : {self.cam_fps} img/s   |   "
            f"Points affichés : {len(self.last_points)}" + det_txt + ("   |   ● REC" if self.rec else ""))

    def closeEvent(self, event):
        if self.rec:
            self._stop_record()
        for worker, thread in ((self.radar_worker, self.radar_thread), (self.cam_worker, self.cam_thread),
                               (self.det_worker, self.det_thread)):
            if worker:
                worker.stop()
            if thread:
                thread.quit()
                thread.wait(2000)
        event.accept()


def main():
    app = QtWidgets.QApplication(sys.argv)
    pg.setConfigOptions(antialias=True)
    win = MainWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
