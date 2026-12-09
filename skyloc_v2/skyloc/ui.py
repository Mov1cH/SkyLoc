"""Interface PyQtGraph : vue de dessus, fiches par cible, ellipses de precision, clavier.
Le traitement (filtrage + suivi) tourne dans le meme fil que l'affichage, trame par trame."""
import os
import queue
import signal
import time
from collections import deque

import numpy as np

from . import tracker as trk

BG, PANEL, TEXT, DIM = '#101318', '#171b22', '#d6dbe3', '#7d8592'
RED, GREEN, ORANGE = '#ff5a5a', '#4fd27a', '#ffb347'
COLORS = [(255, 90, 90), (80, 160, 255), (80, 220, 120), (255, 180, 50), (200, 110, 255),
          (60, 220, 220)]
ELLIPSE_K = 2.0      # ellipse = +/- 2 ecarts-types


def _ellipse(t):
    vals, vecs = np.linalg.eigh(t.P[:2, :2])
    vals = np.sqrt(np.maximum(vals, 1e-6)) * ELLIPSE_K
    a = np.linspace(0, 2 * np.pi, 40)
    e = vecs @ np.vstack([vals[0] * np.cos(a), vals[1] * np.sin(a)])
    return e[0], e[1]


def run(q, stop, prof, frontend, tracker, on_frame=None, mode='DIRECT', recording=False):
    import pyqtgraph as pg
    from pyqtgraph.Qt import QtCore, QtGui, QtWidgets

    pg.setConfigOptions(antialias=True, background=BG, foreground=TEXT)
    app = pg.mkQApp('SkyLoc')
    win = QtWidgets.QWidget()
    win.setWindowTitle(f'SkyLoc v2 - profil {prof.name} - AWR1843BOOST')
    win.resize(1300, 860)
    win.setStyleSheet(f'background:{BG}; color:{TEXT};')
    root = QtWidgets.QVBoxLayout(win)
    body = QtWidgets.QHBoxLayout()
    root.addLayout(body, 1)
    pw = pg.PlotWidget()
    body.addWidget(pw, 1)
    plot = pw.getPlotItem()
    panel = QtWidgets.QLabel()
    panel.setFixedWidth(330)
    panel.setAlignment(QtCore.Qt.AlignTop | QtCore.Qt.AlignLeft)
    panel.setWordWrap(True)
    panel.setTextFormat(QtCore.Qt.RichText)
    panel.setStyleSheet(f'background:{PANEL}; border-radius:8px; padding:12px; font-size:13px;')
    body.addWidget(panel)
    status = QtWidgets.QLabel()
    status.setStyleSheet(f'color:{DIM}; font-size:12px;')
    root.addWidget(status)

    # ---------- decor ----------
    rmax = prof.roi_y[1]
    plot.setAspectLocked(True)
    plot.setXRange(prof.roi_x[0] - 0.3, prof.roi_x[1] + 0.3, padding=0)
    plot.setYRange(-0.4, rmax + 0.4, padding=0)
    plot.showGrid(x=True, y=True, alpha=0.08)
    plot.setLabel('bottom', 'gauche  <-  X (m)  ->  droite')
    plot.setLabel('left', 'distance devant le radar  Y (m)')
    plot.setMenuEnabled(False)
    fov = np.radians(prof.radar.fov_az_deg)
    a = np.linspace(-fov, fov, 120)
    poly = [(0.0, 0.0)] + [(rmax * np.sin(v), rmax * np.cos(v)) for v in a] + [(0.0, 0.0)]
    cone = QtWidgets.QGraphicsPolygonItem(QtGui.QPolygonF([QtCore.QPointF(x, y) for x, y in poly]))
    cone.setBrush(pg.mkBrush(70, 90, 130, 30))
    cone.setPen(pg.mkPen((90, 110, 140, 120)))
    plot.addItem(cone)
    step = 1 if rmax <= 10 else 2
    for r in range(step, int(rmax) + 1, step):
        plot.plot(r * np.sin(a), r * np.cos(a), pen=pg.mkPen((70, 78, 92)))
        lab = pg.TextItem(f'{r} m', color=(120, 128, 140), anchor=(0, 0.5))
        lab.setPos(r * np.sin(fov + 0.04) + 0.05, r * np.cos(fov + 0.04))
        plot.addItem(lab)
    rx, ry = prof.roi_x, prof.roi_y
    plot.plot([rx[0], rx[1], rx[1], rx[0], rx[0]], [ry[0], ry[0], ry[1], ry[1], ry[0]],
              pen=pg.mkPen((90, 140, 255, 160), style=QtCore.Qt.DotLine))
    plot.plot([0], [0], symbol='t1', symbolSize=20, symbolBrush=(240, 240, 240), symbolPen='k')
    sc_clut = pg.ScatterPlotItem(size=4, brush=pg.mkBrush(150, 60, 60, 110), pen=None)
    sc_raw = pg.ScatterPlotItem(size=5, brush=pg.mkBrush(130, 130, 130, 120), pen=None)
    sc_kept = pg.ScatterPlotItem(size=7, brush=pg.mkBrush(255, 255, 255, 230), pen=None)
    for s_ in (sc_clut, sc_raw, sc_kept):
        plot.addItem(s_)

    ui = {'points': True, 'ellipses': True, 'pause': False, 'help': False}
    items, smooth = {}, {}

    def get(tid, col):
        if tid not in items:
            it = {'ell': plot.plot([], [], pen=pg.mkPen((*col, 150))),
                  'trail': plot.plot([], [], pen=pg.mkPen((*col, 170), width=2)),
                  'arrow': plot.plot([], [], pen=pg.mkPen(col, width=3)),
                  'mark': pg.ScatterPlotItem(pen=pg.mkPen('k', width=2)),
                  'lab': pg.TextItem(anchor=(0, 1))}
            plot.addItem(it['mark'])
            plot.addItem(it['lab'])
            items[tid] = it
        return items[tid]

    # ---------- clavier ----------
    Shortcut = getattr(QtGui, 'QShortcut', None) or QtWidgets.QShortcut
    keep = []

    def quit_():
        stop.set()
        app.quit()

    def shot():
        n = time.strftime('capture_%Y%m%d_%H%M%S.png')
        win.grab().save(n)
        print(f'[CAPTURE] {n}')

    def flip(k):
        ui[k] = not ui[k]

    for key, fn in (('R', frontend.clutter.reset), ('P', lambda: flip('points')),
                    ('E', lambda: flip('ellipses')), ('Space', lambda: flip('pause')),
                    ('S', shot), ('H', lambda: flip('help')), ('Escape', quit_), ('Q', quit_)):
        sc = Shortcut(QtGui.QKeySequence(key), win)
        sc.activated.connect(fn)
        keep.append(sc)
    n_int = [0]

    def sigint(*_):
        n_int[0] += 1
        if n_int[0] > 1:
            os._exit(1)
        print('\n[ARRET] fermeture (Ctrl+C encore une fois pour forcer)')
        quit_()
    signal.signal(signal.SIGINT, sigint)

    st = {'last': None, 'lost': 0, 'n': 0, 't0': time.time(), 'fps': 0.0}

    def card(t, x, y, col):
        sr, sl = t.sigma_radial_lateral()
        az = np.degrees(np.arctan2(x, y))
        cote = 'droite' if az > 3 else 'gauche' if az < -3 else 'en face'
        lab = trk.label(t, prof)
        if t.missed > 5:
            etat = f'<span style="color:{ORANGE}">figee ({t.missed * trk.FRAME_PERIOD:.1f} s sans mesure)</span>'
        else:
            etat = f'<span style="color:{GREEN}">suivie</span>'
        alt = (f'altitude <b>{t.alt:+.1f} m</b> &middot; helices {t.spread:.1f} m/s<br>'
               if prof.name == 'drone' else '')
        return (f'<div style="margin-top:8px"><span style="color:{col}; font-size:16px"><b>&#9679; '
                f'{lab} #{t.id}</b></span> &nbsp; {etat}<br>'
                f'<span style="font-size:22px"><b>{np.hypot(x, y):4.2f} m</b></span> &nbsp; '
                f'{abs(az):4.1f}&deg; {cote}<br>{alt}'
                f'vitesse {np.hypot(*t.vel):4.2f} m/s<br>'
                f'<span style="color:{DIM}">precision &plusmn;{ELLIPSE_K * sr * 100:.0f} cm en distance, '
                f'&plusmn;{ELLIPSE_K * sl * 100:.0f} cm sur le cote</span></div>')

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
            dt = (trk.FRAME_PERIOD if st['last'] is None or fr['frame'] <= st['last']
                  else min(20, fr['frame'] - st['last']) * trk.FRAME_PERIOD)
            if st['last'] is not None and fr['frame'] > st['last'] + 1:
                st['lost'] += fr['frame'] - st['last'] - 1
            st['last'] = fr['frame']
            clusters = frontend.process(fr['points'], dt)
            tracker.step(clusters, fr['frame'])
            if on_frame:
                on_frame(fr, clusters, tracker)
            st['n'] += 1
            latest = fr
        now = time.time()
        if now - st['t0'] >= 1:
            st['fps'], st['n'], st['t0'] = st['n'] / (now - st['t0']), 0, now
        if ui['pause']:
            status.setText(f'<b style="color:{ORANGE}">PAUSE</b> (Espace pour reprendre)')
            return
        if latest is None:
            return
        pts, m, c = latest['points'], frontend.kept, frontend.is_clutter
        if ui['points'] and len(pts) and len(m) == len(pts):
            other = ~m & ~c
            sc_clut.setData(pts[c, 0], pts[c, 1])
            sc_raw.setData(pts[other, 0], pts[other, 1])
            sc_kept.setData(pts[m, 0], pts[m, 1])
        else:
            for s_ in (sc_clut, sc_raw, sc_kept):
                s_.setData([], [])

        live, cards = set(), []
        for t in sorted(tracker.tracks, key=lambda t: t.id):
            if not t.confirmed:
                continue
            live.add(t.id)
            col = COLORS[t.id % len(COLORS)]
            hexcol = '#%02x%02x%02x' % col
            it = get(t.id, col)
            x, y = t.pos
            if t.id not in smooth:
                smooth[t.id] = [np.array([x, y]), deque(maxlen=60)]
            sp, tr = smooth[t.id]
            k = min(1.0, np.hypot(x, y) / 5.0)
            sp += (prof.smooth_near + k * (prof.smooth_far - prof.smooth_near)) * (np.array([x, y]) - sp)
            tr.append(sp.copy())
            x, y = float(sp[0]), float(sp[1])
            arr = np.array(tr)
            it['trail'].setData(arr[:, 0], arr[:, 1])
            if ui['ellipses']:
                ex, ey = _ellipse(t)
                it['ell'].setData(ex + x, ey + y)
            else:
                it['ell'].setData([], [])
            frozen = t.missed > 5
            it['mark'].setData([x], [y], size=20, brush=pg.mkBrush(*col, 70 if frozen else 255))
            vx, vy = t.vel
            it['arrow'].setData(*(([x, x + vx], [y, y + vy]) if np.hypot(vx, vy) > 0.3 and not frozen
                                  else ([], [])))
            hstr = f' &middot; h {t.alt:+.1f} m' if prof.name == 'drone' else ''
            it['lab'].setHtml(f'<span style="color:{hexcol}; font-size:13px"><b>'
                              f'{trk.label(t, prof)} #{t.id}</b> {np.hypot(x, y):.1f} m{hstr}</span>')
            it['lab'].setPos(x + 0.15, y + 0.15)
            cards.append(card(t, x, y, hexcol))
        for tid in [i for i in items if i not in live]:
            for o in items.pop(tid).values():
                plot.removeItem(o)
            smooth.pop(tid, None)

        conf = [t for t in tracker.tracks if t.confirmed]
        alarm = [t for t in conf if trk.label(t, prof) in ('DRONE', 'Personne')]
        if alarm:
            word = 'DRONE DETECTE' if prof.name == 'drone' else 'PERSONNE DETECTEE'
            banner = (f'<div style="background:{RED}; color:white; padding:10px; border-radius:6px; '
                      f'font-size:20px"><b>{word} ({len(alarm)})</b></div>')
        elif conf:
            banner = (f'<div style="background:#5a4a1a; color:{ORANGE}; padding:10px; '
                      f'border-radius:6px; font-size:20px"><b>Cible en mouvement ({len(conf)})</b></div>')
        else:
            banner = (f'<div style="background:#1f3a2a; color:{GREEN}; padding:10px; '
                      f'border-radius:6px; font-size:20px"><b>Zone libre</b></div>')
        extra = ''
        if frontend.clutter.learning:
            extra += f'<p style="color:{ORANGE}"><b>Apprentissage du decor...</b> restez hors du champ 2 s</p>'
        if recording:
            extra += f'<p style="color:{RED}"><b>&#9679; ENREGISTREMENT</b></p>'
        help_ = ('<b>Clavier</b><br>R reapprendre le decor<br>P points<br>E ellipses<br>Espace pause<br>'
                 'S capture PNG<br>Echap / Q quitter<br><br><b>Legende</b><br>blanc : points retenus<br>'
                 'gris : points ecartes<br>rouge sombre : decor appris<br>ellipse : zone probable de la '
                 'cible<br>fleche : deplacement en 1 s' if ui['help'] else 'H : aide et legende')
        panel.setText(banner + extra + (''.join(cards) or f'<p style="color:{DIM}">aucune cible suivie</p>')
                      + f'<p style="color:{DIM}; font-size:12px; margin-top:14px">{help_}</p>')
        status.setText(f'{mode} | profil {prof.name} | {st["fps"]:.0f} images/s | trame {latest["frame"]} | '
                       f'perdues {st["lost"]} | points {len(pts)} (retenus {int(m.sum()) if len(m) else 0})')

    timer = QtCore.QTimer()
    timer.timeout.connect(tick)
    timer.start(30)
    win.show()
    print('[CLAVIER] H aide | R decor | P points | E ellipses | Espace pause | S capture | Echap quitter')
    try:
        app.exec() if hasattr(app, 'exec') else app.exec_()
    finally:
        stop.set()
