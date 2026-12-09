"""Skyloc - appli temps reel : radar (principal) + camera telephone (validation IA).

Exemples :
    python run_live.py                                   # source definie dans config.yaml
    python run_live.py --source http://192.168.1.42:8080/video   # telephone "IP Webcam"
    python run_live.py --source test.mp4 --no-radar      # demo camera seule sur une video

Touches : q = quitter, s = capture manuelle, f = plein ecran
"""
from __future__ import annotations

import argparse
import threading
import time

import cv2

from skyloc import ROOT, load_config
from skyloc.alerts import AlertManager
from skyloc.detector import SkyDetector
from skyloc.fusion import Fusion, Verdict
from skyloc.geometry import CameraGeometry
from skyloc.radar import RadarListener
from skyloc.ui import draw


class FrameGrabber:
    """Lit la camera dans un thread : on traite toujours l'image la plus recente
    (evite le retard qui s'accumule avec un flux reseau de telephone)."""

    def __init__(self, source):
        self.cap = cv2.VideoCapture(source)
        if not self.cap.isOpened():
            raise SystemExit(f"Impossible d'ouvrir la source video : {source!r}\n"
                             "-> webcam : essayez --source 1 (2e camera) ; fermez Teams/Discord/Zoom qui "
                             "peuvent bloquer la webcam ; verifiez Parametres Windows > Confidentialite > Camera.")
        if isinstance(source, int):   # webcam : demander la HD (OpenCV ouvre en 640x480 par defaut)
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        self.is_file = isinstance(source, str) and not source.startswith(("http", "rtsp"))
        self.frame, self.ok = None, True
        self.lock = threading.Lock()
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        fps = self.cap.get(cv2.CAP_PROP_FPS) or 30
        while self.ok:
            ok, f = self.cap.read()
            if not ok:
                self.ok = False
                break
            with self.lock:
                self.frame = f
            if self.is_file:
                time.sleep(1 / fps)   # lecture video a vitesse reelle

    def read(self):
        """Derniere image (None si pas encore d'image ou si elle a deja ete lue)."""
        with self.lock:
            f, self.frame = self.frame, None
            return f


def parse_source(s):
    return int(s) if isinstance(s, str) and s.isdigit() else s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "config.yaml"))
    ap.add_argument("--source", help="camera (0), URL du telephone, ou fichier video")
    ap.add_argument("--weights", help="poids du modele (.pt)")
    ap.add_argument("--no-radar", action="store_true", help="mode camera seule")
    ap.add_argument("--device", help="0 = GPU NVIDIA, cpu = processeur")
    args = ap.parse_args()

    cfg = load_config(args.config)
    mcfg, ccfg, rcfg = cfg["model"], cfg["camera"], cfg["radar"]
    source = parse_source(args.source if args.source is not None else ccfg["source"])
    weights = args.weights or str(ROOT / mcfg["weights"])

    print(f"Chargement du modele {weights} ...")
    device = args.device if args.device is not None else mcfg["device"]
    if device == "cpu":
        print("Mode CPU : resolution reduite a 640 pour garder un affichage fluide")
        mcfg["imgsz"] = 640
    det = SkyDetector(weights, cfg["classes"], mcfg["imgsz"], mcfg["conf"], device)
    geom = CameraGeometry(ccfg["azimuth_deg"], ccfg["elevation_deg"], ccfg["hfov_deg"], ccfg["vfov_deg"])
    fusion = Fusion(geom, cfg["fusion"])
    alerts = AlertManager(ROOT / cfg["alert"]["log_dir"], cfg["alert"]["sound"], cfg["alert"]["save_snapshots"])

    radar = None
    if rcfg["enabled"] and not args.no_radar:
        radar = RadarListener(rcfg["listen_host"], rcfg["listen_port"], rcfg["track_timeout_s"]).start()
        print(f"Ecoute radar UDP sur {rcfg['listen_host']}:{rcfg['listen_port']}")

    grab = FrameGrabber(source)
    win = "Skyloc - radar + camera IA"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    fps, t_prev = 0.0, time.time()

    while True:
        frame = grab.read()
        if frame is None:
            if not grab.ok:
                break
            time.sleep(0.01)
            continue
        h, w = frame.shape[:2]

        # 1) pistes radar -> position dans l'image
        states = fusion.project_tracks(radar.tracks() if radar else [], w, h)
        rois = [s.pixel for s in states if s.pixel is not None]
        # 2) IA : plein champ + zoom sur les zones radar
        dets = det.detect(frame, rois, rcfg["roi_size_px"])
        # 3) fusion / vote
        states = fusion.update(dets)

        now = time.time()
        fps = 0.9 * fps + 0.1 * (1.0 / max(now - t_prev, 1e-6))
        t_prev = now
        view = draw(frame, dets, states, fusion.camera_only_alert, fps, radar is not None)

        # 4) alertes (la capture enregistree est l'image annotee)
        active = set()
        for s in states:
            if s.verdict == Verdict.DRONE:
                key = f"R{s.track.id}"
                active.add(key)
                conf = s.matched.conf if s.matched else s.best_drone_conf
                alerts.update(key, "DRONE", view, s.track, conf)
        if fusion.camera_only_alert and not any(s.verdict == Verdict.DRONE for s in states):
            active.add("CAM")
            best = max((d.conf for d in dets if d.cls == "drone"), default=0.0)
            alerts.update("CAM", "CAMERA_SEULE", view, None, best)
        alerts.keep_only(active)

        cv2.imshow(win, view)

        k = cv2.waitKey(1) & 0xFF
        if k == ord("q") or cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
            break
        if k == ord("s"):
            p = ROOT / cfg["alert"]["log_dir"] / f"manuel_{time.strftime('%H-%M-%S')}.jpg"
            cv2.imwrite(str(p), view)
            print(f"Capture : {p}")
        if k == ord("f"):
            full = cv2.getWindowProperty(win, cv2.WND_PROP_FULLSCREEN)
            cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN,
                                  cv2.WINDOW_NORMAL if full == cv2.WINDOW_FULLSCREEN else cv2.WINDOW_FULLSCREEN)

    grab.ok = False
    if radar:
        radar.stop()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
