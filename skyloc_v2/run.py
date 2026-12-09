"""SkyLoc v2 - point d'entree unique.

  python run.py live --profil humain                 radar en direct (profil humain ou drone)
  python run.py live --profil drone --record --debug direct + enregistrement .npz + CSV
  python run.py replay enregistrements/session_X.npz rejoue (aussi les anciens .pkl et debug_*/)
  python run.py eval  enregistrements/session_X.npz --verite verite.csv   score chiffre
  python run.py sim   --scenario couloir             score sur la simulation (sans carte)
  python run.py cfg   drone                          (re)genere configs/drone.cfg
  python run.py live  --profil drone_doppler --record  + carte distance-vitesse (helices)
  python run.py heatmap enregistrements/session_X.npz --image 0   indice helices + image
  python run.py feasibility                          portee / precision attendues
  python run.py ihm   --profil humain                IHM camera iPhone + YOLO couplee au suivi radar
Options utiles : --roi-x -1.0 1.3 (largeur du couloir : supprime les echos sur les murs)
                 --x-sign 1 (si gauche/droite inverses ; -1 par defaut = installation du 05/11)
"""
import argparse
import os
import queue
import sys
import threading
import time

from skyloc import evaluate, feasibility, pipeline, profiles, radar_config, recording, sim

PROFILE_NAMES = ['humain', 'drone', 'drone_doppler']
from skyloc import tracker as trk

HERE = os.path.dirname(os.path.abspath(__file__))


def build_profile(a):
    over = {}
    if getattr(a, 'roi_x', None):
        over['roi_x'] = tuple(a.roi_x)
    if getattr(a, 'roi_y', None):
        over['roi_y'] = tuple(a.roi_y)
    return profiles.get(a.profil, **over)


def cfg_path(prof):
    return os.path.join(HERE, 'configs', f'{prof.name}.cfg')


def write_cfg(prof):
    os.makedirs(os.path.join(HERE, 'configs'), exist_ok=True)
    text = radar_config.cfg_text(prof.radar, title=f'profil {prof.name}')
    with open(cfg_path(prof), 'w') as f:
        f.write(text)
    return text


class DebugCSV:
    """debug_<date>/points.csv, clusters.csv, tracks.csv (une ligne par element et par trame)."""

    def __init__(self, prof):
        self.dir = os.path.join(HERE, 'enregistrements', time.strftime('debug_%Y%m%d_%H%M%S'))
        os.makedirs(self.dir, exist_ok=True)
        self.f = {k: open(os.path.join(self.dir, f'{k}.csv'), 'w', buffering=1)
                  for k in ('points', 'clusters', 'tracks')}
        self.f['points'].write('frame,x,y,z,v,snr,kept,clutter\n')
        self.f['clusters'].write('frame,x,y,r,az_deg,vr,alt,n,snr,v_abs,spread,track\n')
        self.f['tracks'].write('frame,id,confirmed,x,y,vx,vy,range,az_deg,alt,spread,hits,missed,'
                               'sigma_dist,sigma_cote,label\n')
        self.prof = prof
        print(f'[DEBUG] {self.dir}')

    def __call__(self, fr, clusters, tracker, frontend=None):
        n = fr['frame']
        kept = self.fe.kept if hasattr(self, 'fe') else []
        clut = self.fe.is_clutter if hasattr(self, 'fe') else []
        for i, p in enumerate(fr['points']):
            k = int(kept[i]) if i < len(kept) else 0
            c = int(clut[i]) if i < len(clut) else 0
            self.f['points'].write(f'{n},{p[0]:.3f},{p[1]:.3f},{p[2]:.3f},{p[3]:.3f},{p[4]:.1f},{k},{c}\n')
        for j, c in enumerate(clusters):
            self.f['clusters'].write(
                f'{n},{c["x"]:.3f},{c["y"]:.3f},{c["r"]:.3f},{c["az"] * 57.2958:.1f},{c["vr"]:.3f},'
                f'{c["alt"]:.2f},{c["n"]},{c["snr"]:.1f},{c["v_abs"]:.2f},{c["spread"]:.2f},'
                f'{tracker.assoc.get(j, "")}\n')
        for t in tracker.tracks:
            sr, sl = t.sigma_radial_lateral()
            self.f['tracks'].write(
                f'{n},{t.id},{int(t.confirmed)},{t.s[0]:.3f},{t.s[1]:.3f},{t.s[2]:.3f},{t.s[3]:.3f},'
                f'{t.range:.3f},{t.azimuth_deg:.1f},{t.alt:.2f},{t.spread:.2f},{t.hits},{t.missed},'
                f'{sr:.3f},{sl:.3f},{trk.label(t, self.prof)}\n')

    def close(self):
        for f in self.f.values():
            f.close()


def replay_source(frames, q, stop, speed=1.0):
    for fr in frames:
        if stop.is_set():
            break
        q.put(fr)
        time.sleep(trk.FRAME_PERIOD / speed)
    print('[REJEU] termine (Echap pour fermer)')


def cmd_live_or_replay(a, live):
    from skyloc import ui, uart
    prof = build_profile(a)
    trk.FRAME_PERIOD = radar_config.design(prof.radar).frame_ms / 1000.0   # 170 ms en drone_doppler
    q, stop = queue.Queue(), threading.Event()
    rec = [] if (live and a.record) else None
    if live:
        text = write_cfg(prof)
        print(f'[CFG] {cfg_path(prof)}\n{radar_config.summary(radar_config.design(prof.radar))}')

        def src_q(fr):
            if rec is not None:
                rec.append(fr)
            q.put(fr)

        class _Q:
            put = staticmethod(src_q)
        th = threading.Thread(target=uart.live_source, daemon=True,
                              args=(_Q, stop, text, a.cfg_port, a.data_port, a.x_sign, 1.0))
    else:
        frames, meta = recording.load(a.fichier)
        print(f'[REJEU] {len(frames)} trames depuis {a.fichier}')
        th = threading.Thread(target=replay_source, args=(frames, q, stop, a.vitesse), daemon=True)
    th.start()
    fe, tr = pipeline.Frontend(prof), trk.Tracker(prof)
    dbg = DebugCSV(prof) if a.debug else None
    if dbg:
        dbg.fe = fe
    try:
        ui.run(q, stop, prof, fe, tr, on_frame=dbg, mode='DIRECT' if live else 'REJEU',
               recording=rec is not None)
    finally:
        stop.set()
        if dbg:
            dbg.close()
        if rec:
            os.makedirs(os.path.join(HERE, 'enregistrements'), exist_ok=True)
            path = os.path.join(HERE, 'enregistrements', time.strftime('session_%Y%m%d_%H%M%S.npz'))
            recording.save(path, rec, {'profil': prof.name, 'x_sign': a.x_sign,
                                       'cfg': radar_config.cfg_text(prof.radar)})
            print(f'[REC] {len(rec)} trames -> {path}')


def cmd_eval(a):
    prof = build_profile(a)
    frames, _ = recording.load(a.fichier)
    if a.verite:
        truth = evaluate.load_truth(a.verite, frames)
        print(evaluate.report(evaluate.score(evaluate.run_chain(frames, prof), truth),
                              f'{a.fichier} / profil {prof.name}'))
    else:
        print(evaluate.stats_without_truth(frames, prof))
        print('(donner --verite fichier.csv pour avoir les erreurs en cm, voir skyloc/evaluate.py)')


def cmd_sim(a):
    prof = build_profile(a)
    for seed in range(a.graines):
        frames, truth = sim.simulate(a.scenario, seed=seed)
        print(evaluate.report(evaluate.score(evaluate.run_chain(frames, prof), truth),
                              f'simulation {a.scenario} graine {seed} / profil {prof.name}'))


def cmd_cfg(a):
    prof = profiles.get(a.profil_cfg)
    write_cfg(prof)
    print(f'{cfg_path(prof)}\n{radar_config.summary(radar_config.design(prof.radar))}')


def cmd_heatmap(a):
    """Rejoue un enregistrement fait en profil drone_doppler : indice helices par piste, et image
    de la carte distance-vitesse d'une trame (pour verifier l'orientation de la carte)."""
    from skyloc import microdoppler as md
    frames, meta = recording.load(a.fichier)
    prof = profiles.get(meta.get('profil', 'drone_doppler'))
    geo = md.geometry_from_cfg(meta.get('cfg') or radar_config.cfg_text(prof.radar))
    have = [i for i, f in enumerate(frames) if f.get('heatmap') is not None]
    print(f'{len(frames)} trames, {len(have)} avec carte distance-vitesse, {geo}')
    if not have or geo is None:
        print("pas de carte : enregistrer avec  python run.py live --profil drone_doppler --record")
        return
    fp = trk.FRAME_PERIOD = radar_config.design(prof.radar).frame_ms / 1000.0
    fe, tr = pipeline.Frontend(prof), trk.Tracker(prof)
    last = -1
    for f in frames:
        tr.step(fe.process(f['points'], fp), f['frame'])
        tracks = [t for t in tr.tracks if t.confirmed]
        sig = md.track_signatures(f.get('heatmap'), geo, tracks)
        sec = int(f['frame'] * fp)
        if sig and sec != last:
            last = sec
            print(f'{sec:4d} s  ' + '  '.join(f'#{t.id} {t.range:.1f} m {t.vr_pred():+.1f} m/s helices '
                                             f'{sig[t.id]:.2f}' for t in tracks if t.id in sig))
    if a.image is not None:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        i = have[min(a.image, len(have) - 1)]
        m = md.to_matrix(frames[i]['heatmap'], geo)
        v = geo.velocities()
        plt.figure(figsize=(7, 6))
        plt.imshow(m, aspect='auto', origin='lower', cmap='viridis',
                   extent=[v[0], v[-1], 0, geo.n_range * geo.range_res])
        plt.xlabel('vitesse (m/s)')
        plt.ylabel('distance (m)')
        plt.title(f'trame {frames[i]["frame"]} - carte distance-vitesse')
        plt.colorbar(label='log2 amplitude (brut)')
        out = os.path.splitext(a.fichier)[0] + f'_carte_{frames[i]["frame"]}.png'
        plt.savefig(out, dpi=110, bbox_inches='tight')
        print(f'image : {out}')


def cmd_feas(a):
    kw = {}
    if a.snr is not None:
        kw = dict(snr_ref=a.snr, r_ref=a.at, ser_ref=a.ser)
        print(f'Recalage sur une mesure : {a.snr} dB a {a.at} m pour une cible de {a.ser} m2')
    print(feasibility.table(cfar_db=a.cfar, **kw))


def main(argv=None):
    ap = argparse.ArgumentParser(description='SkyLoc v2 - radar AWR1843BOOST')
    sub = ap.add_subparsers(dest='cmd', required=True)

    def common(p):
        p.add_argument('--profil', default='humain', choices=PROFILE_NAMES)
        p.add_argument('--roi-x', type=float, nargs=2, metavar=('GAUCHE', 'DROITE'))
        p.add_argument('--roi-y', type=float, nargs=2, metavar=('MIN', 'MAX'))

    p = sub.add_parser('live'); common(p)
    p.add_argument('--record', action='store_true')
    p.add_argument('--debug', action='store_true')
    p.add_argument('--x-sign', type=float, default=-1.0)
    p.add_argument('--cfg-port'); p.add_argument('--data-port')
    p = sub.add_parser('replay'); common(p)
    p.add_argument('fichier'); p.add_argument('--vitesse', type=float, default=1.0)
    p.add_argument('--debug', action='store_true')
    p = sub.add_parser('eval'); common(p)
    p.add_argument('fichier'); p.add_argument('--verite')
    p = sub.add_parser('sim'); common(p)
    p.add_argument('--scenario', default='couloir', choices=list(sim.SCENARIOS))
    p.add_argument('--graines', type=int, default=3)
    p = sub.add_parser('cfg'); p.add_argument('profil_cfg', choices=PROFILE_NAMES)
    p = sub.add_parser('heatmap', help='indice helices + image de la carte distance-vitesse')
    p.add_argument('fichier'); p.add_argument('--image', type=int, metavar='N',
                                             help='enregistrer l image de la N-ieme carte')
    p = sub.add_parser('ihm', help='camera + YOLO (SkyLock_Humain_Drone) couplee au suivi radar')
    p.add_argument('--profil', default='humain', choices=PROFILE_NAMES)
    p.add_argument('--roi-x', type=float, nargs=2, metavar=('GAUCHE', 'DROITE'))
    p.add_argument('--x-sign', type=float, default=-1.0)
    p = sub.add_parser('feasibility')
    p.add_argument('--cfar', type=float, default=12.0)
    p.add_argument('--snr', type=float, help='SNR mesure sur votre cible (dB)')
    p.add_argument('--at', type=float, default=2.0, help='...a cette distance (m)')
    p.add_argument('--ser', type=float, default=0.03, help='...SER supposee de cette cible (m2)')

    a = ap.parse_args(argv)
    if a.cmd == 'live':
        cmd_live_or_replay(a, True)
    elif a.cmd == 'replay':
        cmd_live_or_replay(a, False)
    elif a.cmd == 'eval':
        cmd_eval(a)
    elif a.cmd == 'sim':
        cmd_sim(a)
    elif a.cmd == 'cfg':
        cmd_cfg(a)
    elif a.cmd == 'heatmap':
        cmd_heatmap(a)
    elif a.cmd == 'ihm':
        import ihm_fusion
        args = ['--profil', a.profil, '--x-sign', str(a.x_sign)]
        if a.roi_x:
            args += ['--roi-x', *map(str, a.roi_x)]
        return ihm_fusion.main(args)
    else:
        cmd_feas(a)


if __name__ == '__main__':
    sys.exit(main())
