"""SkyLoc v2 + camera : l'IHM de SkyLock_Humain_Drone (iPhone + YOLO humains/drones) couplee
au suivi radar SkyLoc v2 (decor appris, amas, filtre de Kalman, profil humain par defaut).

    python run.py ihm                       profil humain
    python run.py ihm --profil drone
    python run.py ihm --roi-x -1.0 1.3      couloir : zone = largeur reelle

Rien n'est recopie : la camera, YOLO, l'enregistrement video viennent de
../SkyLock_Humain_Drone/skylock_ihm.py (importe tel quel), le traitement radar vient de skyloc/.
Seules les parties radar de la fenetre sont remplacees (classe FusionWindow ci-dessous).
"""
import argparse
import csv
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def _find_ihm():
    for d in (os.environ.get('SKYLOCK_IHM'), os.path.join(HERE, '..', 'SkyLock_Humain_Drone'),
              os.path.join(HERE, 'SkyLock_Humain_Drone')):
        if d and os.path.isfile(os.path.join(d, 'skylock_ihm.py')):
            return os.path.abspath(d)
    raise SystemExit('skylock_ihm.py introuvable : le dossier SkyLock_Humain_Drone doit etre a cote '
                     'de skyloc_v2 (ou donner son chemin dans la variable SKYLOCK_IHM).')


IHM_DIR = _find_ihm()
sys.path.insert(0, IHM_DIR)
import skylock_ihm as base  # noqa: E402  (importe PySide6 AVANT pyqtgraph : pyqtgraph utilise PySide6)
from skylock_ihm import QtCore, QtWidgets, cv2, pg  # noqa: E402

sys.path.insert(0, HERE)
from skyloc import fusion, profiles, recording, uart  # noqa: E402
from skyloc.ui import COLORS  # noqa: E402  (memes couleurs de pistes que `run.py live`)

ELLIPSE_K = 2.0
SEEN_S = 0.6           # une piste est « vue par la camera » si un cadre lui a ete associe il y a < 0.6 s


def _bgr(col):
    return int(col[2]), int(col[1]), int(col[0])


class SimV2Worker(QtCore.QObject):
    """Rejoue le simulateur SkyLoc v2 en boucle (couloir pour humain, orbite pour drone)."""
    frame_ready = QtCore.Signal(dict)
    log = QtCore.Signal(str)
    stopped = QtCore.Signal()

    def __init__(self, frames, period):
        super().__init__()
        self.frames, self.period, self._running = frames, period, False

    def stop(self):
        self._running = False

    @QtCore.Slot()
    def run(self):
        self._running = True
        self.log.emit(f'Simulation SkyLoc v2 : {len(self.frames)} trames en boucle.')
        n = 0
        while self._running:
            for fr in self.frames:
                if not self._running:
                    break
                p = fr['points']
                self.frame_ready.emit({'frame': n, 'points': p[:, :4].astype(np.float32),
                                       'snr': p[:, 4].astype(np.float32), 'range_profile': None,
                                       't': time.time(), 'real': True})
                n += 1
                time.sleep(self.period)
        self.log.emit('Simulation arretee.')
        self.stopped.emit()


class V2RadarWorker(QtCore.QObject):
    """Lecture de la carte avec le code de `run.py live` (skyloc/uart.py), celui qui a marche sur le
    Mac le 05/11 : envoi du .cfg ligne par ligne, port config referme, puis lecture du port donnees."""
    frame_ready = QtCore.Signal(dict)
    log = QtCore.Signal(str)
    stopped = QtCore.Signal()

    def __init__(self, cli, data, cfg_text):
        super().__init__()
        self.cli, self.data, self.cfg_text, self._running = cli, data, cfg_text, False

    def stop(self):
        self._running = False

    @QtCore.Slot()
    def run(self):
        import serial
        self._running = True
        try:
            self.log.emit(f'[PORTS] config = {self.cli}, donnees = {self.data}')
            bad = uart.send_cfg(self.cli, self.cfg_text, self.log.emit)
            self.log.emit('[CFG] OK : toutes les lignes acceptees' if not bad
                          else f'[CFG] {len(bad)} ligne(s) refusee(s) (voir ci-dessus)')
            with serial.Serial(self.data, uart.DATA_BAUD, timeout=0.05) as ser:
                ser.reset_input_buffer()
                buf, n, t0, warned = b'', 0, time.time(), False
                while self._running:
                    buf += ser.read(4096)
                    frames, buf = uart.split_frames(buf)
                    for fr in frames:
                        p = fr['points']
                        self.frame_ready.emit({'frame': fr['frame'], 'points': p[:, :4].astype(np.float32),
                                               'snr': p[:, 4].astype(np.float32), 'range_profile': None,
                                               't': time.time()})
                    if frames and n == 0:
                        self.log.emit('[DATA] premieres trames recues')
                    n += len(frames)
                    if n == 0 and not warned and time.time() - t0 > 3:
                        warned = True
                        self.log.emit('[DATA] aucune trame en 3 s : appuyer sur RESET de la carte, '
                                      'puis Arreter / Demarrer le radar')
            uart.stop_sensor(self.cli)
            self.log.emit('Radar arrete.')
        except Exception as e:
            self.log.emit(f'[ERREUR radar] {e}')
        finally:
            self.stopped.emit()


class _Relay(QtCore.QObject):
    """Relais qui vit dans le fil de l'interface. Les signaux des fils radar / camera / IA y sont
    branches signal-a-signal (donc mis en file d'attente par Qt), puis relayes vers la fenetre.
    Sans lui, avec PySide6 6.12, une sous-classe qui redefinit on_radar_frame recevait les trames
    directement dans le fil radar (dessin pyqtgraph hors du fil de l'interface = plantages)."""
    log = QtCore.Signal(str)
    radar = QtCore.Signal(dict)
    camera = QtCore.Signal(object, float)
    dets = QtCore.Signal(list, float, float)
    radar_stopped = QtCore.Signal()
    camera_stopped = QtCore.Signal()
    det_stopped = QtCore.Signal()


class FusionWindow(base.MainWindow):
    def __init__(self, profile='humain', x_sign=-1.0, roi_x=None):
        self.profile0, self.x_sign0, self.roi_x0 = profile, x_sign, roi_x
        self.rt = None                    # suivi SkyLoc v2 (None = ancien affichage des points)
        self.track_items = {}
        self.cam_seen = {}                # id piste -> heure de la derniere association camera
        self.matches = {}
        self.rec_frames = None
        self.last_prof = None
        self._radar_t0, self._radar_warned = 0.0, True
        self._n_radar = 0
        super().__init__()
        self.setWindowTitle('SkyLoc v2 + camera - radar AWR1843BOOST + iPhone')
        r = self._relay = _Relay(self)
        # fonctions anonymes : appel direct dans le fil de l'interface, vers les methodes redefinies
        r.log.connect(lambda m: self.log(m))
        r.radar.connect(lambda fr: self.on_radar_frame(fr))
        r.camera.connect(lambda f, t: self.on_camera_frame(f, t))
        r.dets.connect(lambda d, t, ms: self.on_detections(d, t, ms))
        r.radar_stopped.connect(lambda: self._radar_stopped())
        r.camera_stopped.connect(lambda: self._camera_stopped())
        r.det_stopped.connect(lambda: self._detector_stopped())

    def _start_worker(self, worker, kind):
        """Comme skylock_ihm, mais tout passe par le relais (voir _Relay)."""
        r = self._relay
        thread = QtCore.QThread(self)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.log.connect(r.log)
        worker.stopped.connect(thread.quit)
        if kind == 'radar':
            worker.frame_ready.connect(r.radar)
            worker.stopped.connect(r.radar_stopped)
            self.radar_worker, self.radar_thread = worker, thread
        elif kind == 'detector':
            worker.detections.connect(r.dets)
            worker.stopped.connect(r.det_stopped)
            self.det_worker, self.det_thread = worker, thread
        else:
            worker.frame_ready.connect(r.camera)
            worker.stopped.connect(r.camera_stopped)
            self.cam_worker, self.cam_thread = worker, thread
        thread.start()

    # ---------------------------------------------------------------- interface
    def _build_ui(self):
        super()._build_ui()
        ctrl = self.btn_radar.parentWidget().parentWidget().layout()

        g = QtWidgets.QGroupBox('Suivi des cibles (SkyLoc v2)')
        f = QtWidgets.QFormLayout(g)
        self.track_check = QtWidgets.QCheckBox('Activer le suivi SkyLoc v2')
        self.track_check.setChecked(True)
        self.track_check.setToolTip('Decoche : ancien affichage des points bruts (IHM du 22/09).')
        self.profile_combo = QtWidgets.QComboBox()
        self.profile_combo.addItems(['humain', 'drone'])
        self.profile_combo.setCurrentText(self.profile0)
        self.xsign_check = QtWidgets.QCheckBox('Inverser gauche / droite du radar')
        self.xsign_check.setChecked(self.x_sign0 < 0)
        self.xsign_check.setToolTip('Coche = x_sign -1, comme `run.py live` (installation du 05/11).\n'
                                    "S'applique a tout : vue de dessus, suivi et projection sur la video.")
        self.roi_left = QtWidgets.QDoubleSpinBox(minimum=-10, maximum=0, singleStep=0.1, suffix=' m')
        self.roi_right = QtWidgets.QDoubleSpinBox(minimum=0, maximum=10, singleStep=0.1, suffix=' m')
        tip = 'Zone utile sur le cote. Dans un couloir : mettre la largeur reelle (supprime les echos sur les murs).'
        self.roi_left.setToolTip(tip)
        self.roi_right.setToolTip(tip)
        roi_row = QtWidgets.QHBoxLayout()
        roi_row.addWidget(self.roi_left)
        roi_row.addWidget(QtWidgets.QLabel('a'))
        roi_row.addWidget(self.roi_right)
        btn_clutter = QtWidgets.QPushButton('Reapprendre le decor')
        btn_clutter.setToolTip('Rester hors du champ du radar 2 s (les meubles peuvent rester).')
        btn_clutter.clicked.connect(self.reset_clutter)
        self.track_panel = QtWidgets.QLabel('Radar arrete')
        self.track_panel.setTextFormat(QtCore.Qt.RichText)
        self.track_panel.setWordWrap(True)
        self.track_panel.setStyleSheet('background:#171b22; color:#d6dbe3; border-radius:6px; padding:8px;')
        f.addRow(self.track_check)
        f.addRow('Profil', self.profile_combo)
        f.addRow(self.xsign_check)
        f.addRow('Zone X', roi_row)
        f.addRow(btn_clutter)
        f.addRow(self.track_panel)
        ctrl.insertWidget(1, g)

        # camera : l'ancienne inversion de X (projection seule) est remplacee par celle du radar
        self.flipx_check.setChecked(False)
        self.flipx_check.setVisible(False)
        self.overlay_check.setChecked(False)
        self.overlay_check.setText('Projeter les points radar retenus')
        self.track_overlay_check = QtWidgets.QCheckBox('Projeter les pistes radar')
        self.track_overlay_check.setChecked(True)
        form = self.overlay_check.parentWidget().layout()
        row, _ = form.getWidgetPosition(self.overlay_check)
        form.insertRow(row, self.track_overlay_check)
        # image camera a l'envers (Camo / iPhone en miroir ou tenu tete en bas)
        self.mirror_check = QtWidgets.QCheckBox('Image en miroir (gauche / droite)')
        self.mirror_check.setToolTip("Redresse l'image AVANT YOLO, la projection radar et l'enregistrement.")
        self.upside_check = QtWidgets.QCheckBox('Image a l\'envers (haut / bas)')
        self.upside_check.setToolTip("Redresse l'image AVANT YOLO, la projection radar et l'enregistrement.")
        row, _ = form.getWidgetPosition(self.hfov_spin)
        form.insertRow(row, self.upside_check)
        form.insertRow(row, self.mirror_check)

        # vue de dessus : decor appris, points ecartes, zone
        self.sc_clut = pg.ScatterPlotItem(size=5, brush=pg.mkBrush(150, 60, 60, 120), pen=None)
        self.sc_off = pg.ScatterPlotItem(size=5, brush=pg.mkBrush(130, 130, 130, 110), pen=None)
        self.plot.addItem(self.sc_clut)
        self.plot.addItem(self.sc_off)
        self.roi_item = pg.PlotCurveItem(pen=pg.mkPen((90, 140, 255, 160), style=QtCore.Qt.DotLine))
        self.plot.addItem(self.roi_item)

        self.profile_combo.currentTextChanged.connect(self._profile_changed)
        self.track_check.toggled.connect(self._profile_changed)
        self._profile_changed()

    def _profile_changed(self, *_):
        p = profiles.get(self.profile_combo.currentText())
        rx = self.roi_x0 if (self.roi_x0 and p.name == self.profile0) else p.roi_x
        self.roi_left.setValue(rx[0])
        self.roi_right.setValue(rx[1])
        cur = self.cfg_edit.text().strip()
        if not cur or os.path.dirname(os.path.abspath(cur)) == os.path.join(HERE, 'configs'):
            path = fusion.profile_cfg_path(p.name)
            if path:
                self.cfg_edit.setText(path)
        on = self.track_check.isChecked()
        self.min_speed.setEnabled(not on)
        self.min_snr.setEnabled(not on)
        if on:
            self.max_range.setValue(p.roi_y[1] + 1)

    def _draw_rings(self):
        rmax = self.max_range.value()
        if rmax > 15:
            return super()._draw_rings()
        for it in self.ring_items:
            self.plot.removeItem(it)
        self.ring_items = []
        th = np.radians(np.linspace(-60, 60, 121))
        pen = pg.mkPen((120, 120, 120), style=QtCore.Qt.DashLine)
        for r in np.arange(1, rmax + 0.1, 1.0):
            it = pg.PlotCurveItem(r * np.sin(th), r * np.cos(th), pen=pen)
            self.plot.addItem(it)
            self.ring_items.append(it)
        for a in (-60, 60):
            it = pg.PlotCurveItem([0, rmax * math.sin(math.radians(a))],
                                  [0, rmax * math.cos(math.radians(a))], pen=pen)
            self.plot.addItem(it)
            self.ring_items.append(it)
        self.plot.setXRange(-rmax * 0.8, rmax * 0.8)
        self.plot.setYRange(0, rmax)

    def refresh_ports(self):
        """Comme skylock_ihm, mais choisit aussi les ports de la carte sur macOS / Linux :
        deux ports « XDS110 » (/dev/cu.usbmodem...) ; le premier = config, le second = donnees
        (meme regle que `run.py live`). Sans ca, le Mac proposait /dev/cu.debug-console."""
        super().refresh_ports()
        try:
            cp, dp, seen = uart.find_ports()
        except Exception as e:
            self.log(f'Recherche des ports : {e}')
            return
        for combo, dev in ((self.cli_combo, cp), (self.data_combo, dp)):
            i = combo.findData(dev) if dev else -1
            if i >= 0:
                combo.setCurrentIndex(i)
        if cp and dp:
            self.log(f'Carte radar trouvee : config = {cp}, donnees = {dp}')
        else:
            self.log('Carte radar NON trouvee (aucun port XDS110). Brancher la carte en USB, '
                     'attendre 5 s puis « Rafraichir les ports ». Ports vus : '
                     + (', '.join(d for d, _ in seen) or 'aucun'))

    def reset_clutter(self):
        if self.rt:
            self.rt.reset_clutter()
            self.log('Decor remis a zero : rester hors du champ 2 s.')

    @property
    def x_sign(self):
        return -1.0 if self.xsign_check.isChecked() else 1.0

    # ---------------------------------------------------------------- radar
    def toggle_radar(self):
        if self.radar_worker:
            return super().toggle_radar()
        self.rt = None
        self._clear_tracks()
        if not self.track_check.isChecked():
            return super().toggle_radar()
        name = self.profile_combo.currentText()
        if self.sim_check.isChecked():
            period = 0.05
            self.range_res = None
            self._start_worker(SimV2Worker(fusion.sim_frames(name), period), 'radar')
            self.btn_radar.setText('Arreter le radar')
        else:
            cli, data = self.cli_combo.currentData(), self.data_combo.currentData()
            if not cli or not data or cli == data:
                self.log('Choisir deux ports differents : CLI = 1er usbmodem, DATA = 2e usbmodem '
                         '(« Rafraichir les ports » les choisit tout seul quand la carte est branchee).')
                return
            path = self.cfg_edit.text().strip()
            try:
                with open(path, encoding='utf-8', errors='ignore') as fh:
                    text = fh.read()
            except OSError as e:
                self.log(f'Lecture du .cfg impossible : {e}')
                return
            self.cfg_lines = [l.strip() for l in text.splitlines() if l.strip() and not l.strip().startswith('%')]
            self.range_res = base.range_resolution_from_cfg(self.cfg_lines)
            self._start_worker(V2RadarWorker(cli, data, text), 'radar')
            self.btn_radar.setText('Arreter le radar')
            period = fusion.frame_period_from_cfg(self.cfg_lines)
            if period is None:
                period = 0.05
                self.log('Periode de trame absente du .cfg : 50 ms supposes.')
            if self.cfg_edit.text().strip() != (fusion.profile_cfg_path(name) or ''):
                self.log(f'Attention : .cfg different de configs/{name}.cfg ; le suivi est regle '
                         f'pour celui-ci (portee, vitesse max).')
        self._radar_t0, self._radar_warned = time.time(), False
        roi = (self.roi_left.value(), self.roi_right.value())
        self.rt = fusion.RadarTracking(name, frame_period=period, roi_x=roi)
        self.last_prof = self.rt.prof
        p = self.rt.prof
        self.roi_item.setData([roi[0], roi[1], roi[1], roi[0], roi[0]],
                              [p.roi_y[0], p.roi_y[0], p.roi_y[1], p.roi_y[1], p.roi_y[0]])
        self.max_range.setValue(p.roi_y[1] + 1)
        self.log(f'Suivi SkyLoc v2 : profil {p.name}, trame {period * 1000:.0f} ms, zone X {roi[0]:+.1f} a '
                 f'{roi[1]:+.1f} m, Y {p.roi_y[0]} a {p.roi_y[1]} m, x_sign {self.x_sign:+.0f}. '
                 'Rester hors du champ 2 s (apprentissage du decor).')

    def _radar_stopped(self):
        super()._radar_stopped()
        self._clear_tracks()
        self.rt = None
        self.track_panel.setText('Radar arrete')

    def on_radar_frame(self, fr):
        pts4 = fr['points']
        if not fr.get('real') and len(pts4):
            pts4 = pts4.copy()
            pts4[:, 0] *= self.x_sign                      # repere reel une fois pour toutes
        fr = dict(fr, points=pts4)
        if self.rt is None:
            return super().on_radar_frame(fr)

        self.radar_count += 1
        pts5 = fusion.to_skyloc_points(pts4, fr['snr'], x_sign=1.0)
        self.rt.step(fr['frame'], pts5)
        kept, clut = self.rt.kept, self.rt.is_clutter
        if len(kept) != len(pts5):
            kept = clut = np.zeros(len(pts5), bool)
        self.last_points = pts4[kept]
        self.last_snr = pts5[kept, 4]
        self.last_radar_t = fr['t']

        k = pts4[kept]
        self.scatter.setData(x=k[:, 0], y=k[:, 1], brush=[
            pg.mkBrush(239, 83, 80) if v < -0.1 else pg.mkBrush(66, 165, 245) if v > 0.1
            else pg.mkBrush(170, 170, 170) for v in k[:, 3]])
        other = ~kept & ~clut
        self.sc_clut.setData(pts4[clut, 0], pts4[clut, 1])
        self.sc_off.setData(pts4[other, 0], pts4[other, 1])
        rp = fr.get('range_profile')
        if rp is not None and len(rp):
            self.rp_curve.setData(np.arange(len(rp)) * (self.range_res or 1.0), rp)

        conf = self.rt.confirmed()
        self._draw_tracks(conf)
        self._n_radar += 1
        if self._n_radar % 5 == 0:
            self._update_panel(conf)
        if self.rec:
            self._record_radar(fr, pts5, conf)

    # ---------------------------------------------------------------- pistes (vue de dessus)
    def _clear_tracks(self):
        for it in self.track_items.values():
            for o in it.values():
                self.plot.removeItem(o)
        self.track_items = {}
        self.cam_seen, self.matches = {}, {}
        for s in (getattr(self, 'sc_clut', None), getattr(self, 'sc_off', None)):
            if s is not None:
                s.setData([], [])

    def _seen(self, t):
        return time.time() - self.cam_seen.get(t.id, 0.0) < SEEN_S

    def _draw_tracks(self, conf):
        live = set()
        for t in conf:
            live.add(t.id)
            col = COLORS[t.id % len(COLORS)]
            if t.id not in self.track_items:
                it = {'ell': pg.PlotCurveItem(pen=pg.mkPen((*col, 150))),
                      'trail': pg.PlotCurveItem(pen=pg.mkPen((*col, 170), width=2)),
                      'arrow': pg.PlotCurveItem(pen=pg.mkPen(col, width=3)),
                      'mark': pg.ScatterPlotItem(),
                      'lab': pg.TextItem(anchor=(0, 1))}
                for o in it.values():
                    self.plot.addItem(o)
                self.track_items[t.id] = it
            it = self.track_items[t.id]
            x, y = t.pos
            tr = np.array(t.trail)
            it['trail'].setData(tr[:, 0], tr[:, 1])
            ex, ey = fusion.ellipse(t, ELLIPSE_K)
            it['ell'].setData(ex + x, ey + y)
            frozen = t.missed > 5
            seen = self._seen(t)
            it['mark'].setData([x], [y], size=20, brush=pg.mkBrush(*col, 70 if frozen else 255),
                               pen=pg.mkPen('w' if seen else 'k', width=3 if seen else 2))
            vx, vy = t.vel
            if math.hypot(vx, vy) > 0.3 and not frozen:
                it['arrow'].setData([x, x + vx], [y, y + vy])
            else:
                it['arrow'].setData([], [])
            cam = ' &#10003; camera' if seen else ''
            it['lab'].setHtml(f'<span style="color:#%02x%02x%02x; font-size:13px"><b>{self.rt.label(t)} '
                              f'#{t.id}</b> {t.range:.1f} m{cam}</span>' % col)
            it['lab'].setPos(x + 0.15, y + 0.15)
        for tid in [i for i in self.track_items if i not in live]:
            for o in self.track_items.pop(tid).values():
                self.plot.removeItem(o)

    def _update_panel(self, conf):
        rows = []
        if self.rt.learning:
            rows.append('<p style="color:#ffb347"><b>Apprentissage du decor...</b> restez hors du champ 2 s</p>')
        for t in sorted(conf, key=lambda t: t.id):
            col = '#%02x%02x%02x' % COLORS[t.id % len(COLORS)]
            sr, sl = t.sigma_radial_lateral()
            az = t.azimuth_deg
            if self._seen(t):
                cam = '<span style="color:#4fd27a">vue camera</span>'
            elif self.det_worker:
                cam = '<span style="color:#ffb347">radar seul</span>'
            else:
                cam = ''
            etat = (f'<span style="color:#ffb347">figee {t.missed * self.rt.frame_period:.1f} s</span>'
                    if t.missed > 5 else '')
            alt = f' &middot; h {t.alt:+.1f} m' if self.rt.prof.name == 'drone' else ''
            rows.append(f'<div style="margin-top:4px"><b style="color:{col}">&#9679; {self.rt.label(t)} #{t.id}</b> '
                        f'{cam} {etat}<br><b style="font-size:15px">{t.range:.2f} m</b> &nbsp;'
                        f'{abs(az):.0f}&deg; {fusion.side_word(az)} &middot; {math.hypot(*t.vel):.1f} m/s{alt}<br>'
                        f'<span style="color:#7d8592">&plusmn;{ELLIPSE_K * sr * 100:.0f} cm en distance, '
                        f'&plusmn;{ELLIPSE_K * sl * 100:.0f} cm sur le cote</span></div>')
        self.track_panel.setText(''.join(rows) or '<span style="color:#7d8592">aucune cible suivie</span>')

    # ---------------------------------------------------------------- camera
    def _project(self, pts, w, h):
        return fusion.project(pts[:, :3], w, h, self.hfov_spin.value())   # x deja dans le repere reel

    def _associate(self, w, h):
        self.matches = {}
        if self.rt is None or not (self.det_worker and self.last_dets and self._dets_fresh()):
            return
        cls = fusion.YOLO_CLASS.get(self.rt.prof.name, 'person')
        self.matches = fusion.match_boxes(self.last_dets, self.rt.confirmed(), w, h,
                                          self.hfov_spin.value(), yolo_class=cls)
        now = time.time()
        for t in self.matches.values():
            self.cam_seen[t.id] = now

    def _draw_detections(self, disp, u, v, valid, scale):
        if self.rt is None:
            return super()._draw_detections(disp, u, v, valid, scale)
        order = sorted(range(len(self.last_dets)), key=lambda i: self.last_dets[i][0] == 'drone')
        for i in order:
            name, conf, x1, y1, x2, y2 = self.last_dets[i]
            t = self.matches.get(i)
            extra = f' | #{t.id} {t.range:.1f} m {math.hypot(*t.vel):.1f} m/s' if t else ''
            base.draw_detection(disp, name, conf, (x1, y1, x2, y2), extra, scale)

    def _draw_banner(self, disp, scale):
        dets = self.last_dets if (self.det_worker and self._dets_fresh()) else []
        n_drone = sum(1 for d in dets if d[0] == 'drone')
        n_pers = sum(1 for d in dets if d[0] == 'person')
        conf = self.rt.confirmed() if self.rt else []
        unseen = [t for t in conf if not self._seen(t)]
        word = 'personne(s)' if (self.rt and self.rt.prof.name == 'humain') else 'cible(s)'
        if n_drone:
            text, (col, tcol) = f'DRONE DETECTE ({n_drone})', base.CLASS_COLOR['drone']
            if n_pers:
                text += f' | {n_pers} humain(s)'
            if self.rt:
                text += f' | radar : {len(conf)}'
        elif n_pers:
            text, (col, tcol) = f'{n_pers} humain(s)', base.CLASS_COLOR['person']
            if self.rt:
                text += f' | radar : {len(conf)}'
        elif conf:
            text = f'RADAR : {len(conf)} {word}' + (' non vue(s) par la camera' if self.det_worker and unseen else '')
            col, tcol = (40, 160, 255), (0, 0, 0)
        else:
            return
        fs = 0.8 * scale
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, fs, 2 * scale)
        x = max(0, (disp.shape[1] - tw) // 2)
        y0 = disp.shape[0] - th - 24
        cv2.rectangle(disp, (x - 12, y0), (x + tw + 12, y0 + th + 16), col, -1)
        cv2.putText(disp, text, (x, y0 + th + 8), cv2.FONT_HERSHEY_SIMPLEX, fs, tcol, 2 * scale, cv2.LINE_AA)

    def _draw_tracks_on_video(self, disp, scale):
        conf = self.rt.confirmed()
        if not conf:
            return
        h, w = disp.shape[:2]
        xyz = np.array([[t.pos[0], t.pos[1], t.alt] for t in conf])
        u, v, ok = fusion.project(xyz, w, h, self.hfov_spin.value())
        for t, uu, vv, good in zip(conf, u, v, ok):
            if not good:
                continue
            col = _bgr(COLORS[t.id % len(COLORS)])
            txt = f'#{t.id} {t.range:.1f}m'
            vv = int(min(max(vv, 30 * scale), h - 60 * scale))
            if 0 <= uu < w:
                c = (int(uu), vv)
                cv2.circle(disp, c, 16 * scale, col, 3 * scale)
                cv2.drawMarker(disp, c, col, cv2.MARKER_CROSS, 12 * scale, 2 * scale)
                cv2.putText(disp, txt, (c[0] + 20 * scale, c[1] + 5 * scale), cv2.FONT_HERSHEY_SIMPLEX,
                            0.6 * scale, (0, 0, 0), 4 * scale, cv2.LINE_AA)
                cv2.putText(disp, txt, (c[0] + 20 * scale, c[1] + 5 * scale), cv2.FONT_HERSHEY_SIMPLEX,
                            0.6 * scale, col, 2 * scale, cv2.LINE_AA)
            else:                                           # hors champ camera : fleche au bord
                left = uu < 0
                txt = ('<- ' + txt) if left else (txt + ' ->')
                (tw, _), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.6 * scale, 2 * scale)
                x0 = 8 if left else w - tw - 8
                cv2.putText(disp, txt, (x0, vv), cv2.FONT_HERSHEY_SIMPLEX, 0.6 * scale, (0, 0, 0),
                            4 * scale, cv2.LINE_AA)
                cv2.putText(disp, txt, (x0, vv), cv2.FONT_HERSHEY_SIMPLEX, 0.6 * scale, col,
                            2 * scale, cv2.LINE_AA)

    def _upright(self, frame):
        h, v = self.mirror_check.isChecked(), self.upside_check.isChecked()
        if h and v:
            return cv2.flip(frame, -1)
        if h:
            return cv2.flip(frame, 1)
        if v:
            return cv2.flip(frame, 0)
        return frame

    def on_camera_frame(self, frame, t):
        frame = self._upright(frame)
        if self.rt is None:
            return super().on_camera_frame(frame, t)
        self.cam_count += 1
        if self.rec:
            self._record_frame(frame, t)
        if self.det_worker:
            self.det_worker.submit(frame, t)
        disp = frame.copy()
        h, w = disp.shape[:2]
        scale = max(1, w // 960)
        self._associate(w, h)
        if self.det_worker and self.last_dets and self._dets_fresh():
            self._draw_detections(disp, None, None, None, scale)
        radar_ok = time.time() - self.last_radar_t < 0.5
        if radar_ok and self.overlay_check.isChecked() and len(self.last_points):
            u, v, ok = self._project(self.last_points, w, h)
            for uu, vv, good, p in zip(u, v, ok, self.last_points):
                if good and 0 <= uu < w and 0 <= vv < h:
                    color = (80, 83, 239) if p[3] < -0.1 else ((245, 165, 66) if p[3] > 0.1 else (170, 170, 170))
                    cv2.circle(disp, (int(uu), int(vv)), 6 * scale, color, 2 * scale)
        if radar_ok and self.track_overlay_check.isChecked():
            self._draw_tracks_on_video(disp, scale)
        self._draw_banner(disp, scale)
        self._draw_ai_state(disp, scale)
        if self.rec:
            cv2.circle(disp, (30, 30), 12, (0, 0, 255), -1)
        rgb = cv2.cvtColor(disp, cv2.COLOR_BGR2RGB)
        img = base.QtGui.QImage(rgb.data, w, h, 3 * w, base.QtGui.QImage.Format_RGB888).copy()
        pix = base.QtGui.QPixmap.fromImage(img).scaled(self.video_label.size(), QtCore.Qt.KeepAspectRatio,
                                                       QtCore.Qt.SmoothTransformation)
        self.video_label.setPixmap(pix)

    # ---------------------------------------------------------------- enregistrement
    def toggle_record(self):
        was = self.rec
        super().toggle_record()
        if was or not self.rec:
            return
        folder = self.rec['folder']
        f = open(os.path.join(folder, 'radar_pistes.csv'), 'w', newline='')
        self.rec['tracks_f'], self.rec['tracks_csv'] = f, csv.writer(f)
        self.rec['tracks_csv'].writerow(['t_unix', 'radar_frame', 'id', 'x', 'y', 'vx', 'vy', 'distance',
                                         'azimut_deg', 'alt', 'sigma_dist', 'sigma_cote', 'label', 'vu_camera'])
        self.rec_frames = []
        with open(os.path.join(folder, 'LISEZMOI.txt'), 'w') as fh:
            fh.write('radar_points.csv : x deja dans le repere reel (x_sign applique).\n'
                     'radar_pistes.csv : pistes confirmees SkyLoc v2, vu_camera = 1 si un cadre YOLO lui est associe.\n'
                     'radar_v2.npz     : se rejoue avec  python run.py replay <ce dossier>/radar_v2.npz\n')

    def _record_radar(self, fr, pts5, conf):
        snr = fr['snr']
        for i, p in enumerate(fr['points']):
            s = snr[i] if snr is not None and i < len(snr) else ''
            self.rec['radar_csv'].writerow([f"{fr['t']:.4f}", fr['frame'], *[f'{c:.3f}' for c in p], s])
        self.rec_frames.append({'frame': int(fr['frame']), 'points': pts5})
        for t in conf:
            sr, sl = t.sigma_radial_lateral()
            self.rec['tracks_csv'].writerow([
                f"{fr['t']:.4f}", fr['frame'], t.id, f'{t.s[0]:.3f}', f'{t.s[1]:.3f}', f'{t.s[2]:.3f}',
                f'{t.s[3]:.3f}', f'{t.range:.3f}', f'{t.azimuth_deg:.1f}', f'{t.alt:.2f}', f'{sr:.3f}',
                f'{sl:.3f}', self.rt.label(t), int(self._seen(t))])

    def _stop_record(self):
        rec, frames = self.rec, self.rec_frames
        super()._stop_record()
        self.rec_frames = None
        if 'tracks_f' in rec:
            rec['tracks_f'].close()
        prof = getattr(self, 'last_prof', None)
        if frames and prof:
            path = os.path.join(rec['folder'], 'radar_v2.npz')
            recording.save(path, frames, {'profil': prof.name, 'x_sign': self.x_sign,
                                          'roi_x': list(prof.roi_x), 'source': 'ihm_fusion',
                                          'cfg': '\n'.join(self.cfg_lines)})
            self.log(f'{len(frames)} trames radar -> {path}')

    # ---------------------------------------------------------------- barre d'etat
    def _update_stats(self):
        super()._update_stats()
        if self.rt is None:
            return
        if (self.radar_worker and self.rt.last_frame is None and not self._radar_warned
                and time.time() - self._radar_t0 > 4):
            self._radar_warned = True
            self.log('AUCUNE TRAME RADAR depuis 4 s. Verifier : 1) les ports (CLI = 1er usbmodem, '
                     'DATA = 2e usbmodem, pas debug-console) ; 2) la carte en mode fonctionnel '
                     '(interrupteurs SOP) avec la demo Out-Of-Box flashee ; 3) appuyer sur RESET de la '
                     'carte, puis Arreter / Demarrer le radar.')
        conf = self.rt.confirmed()
        seen = sum(1 for t in conf if self._seen(t))
        msg = f'   |   Pistes : {len(conf)}'
        if self.det_worker:
            msg += f' (vues camera : {seen})'
        msg += f'   |   trames perdues : {self.rt.lost}'
        if self.rt.learning:
            msg += '   |   APPRENTISSAGE DU DECOR'
        self.status.showMessage(self.status.currentMessage() + msg)


def main(argv=None):
    ap = argparse.ArgumentParser(description='SkyLoc v2 + camera (YOLO)')
    ap.add_argument('--profil', default='humain', choices=['humain', 'drone'])
    ap.add_argument('--x-sign', type=float, default=-1.0)
    ap.add_argument('--roi-x', type=float, nargs=2, metavar=('GAUCHE', 'DROITE'))
    a = ap.parse_args(argv)
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    pg.setConfigOptions(antialias=True)
    win = FusionWindow(a.profil, a.x_sign, tuple(a.roi_x) if a.roi_x else None)
    win.show()
    return app.exec()


if __name__ == '__main__':
    sys.exit(main())
