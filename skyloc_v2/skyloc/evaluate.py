"""Evaluation chiffree d'un reglage : on rejoue un enregistrement dans la chaine complete
et on compare a la verite terrain (simulation, ou fichier de reference mesure au metre).

Fichier de reference (CSV) : une ligne par point de passage, positions interpolees entre deux
lignes du meme id ; une cible immobile = deux lignes a la meme position.
    t,id,x,y
    10.0,1,0.3,1.0
    20.0,1,0.3,4.51
    30.0,1,0.3,4.51
t = secondes depuis la premiere trame de l'enregistrement.
"""
import numpy as np
from scipy.optimize import linear_sum_assignment

from . import pipeline, tracker as trk

MATCH_DIST = 1.5    # m : au-dela, une piste ne "voit" pas la cible


def run_chain(frames, prof):
    """Rejoue les trames ; renvoie, par trame, la liste (id, x, y, confirmee, label)."""
    trk.Track._next = 1
    fe, tr = pipeline.Frontend(prof), trk.Tracker(prof)
    out, last = [], None
    for fr in frames:
        dt = trk.FRAME_PERIOD if last is None else max(1, fr['frame'] - last) * trk.FRAME_PERIOD
        last = fr['frame']
        tr.step(fe.process(fr['points'], dt), fr['frame'])
        out.append([(t.id, *t.pos, t.alt, trk.label(t, prof)) for t in tr.tracks if t.confirmed])
    return out


def load_truth(path, frames):
    import pandas as pd
    df = pd.read_csv(path)
    f0 = frames[0]['frame']
    truth = []
    for fr in frames:
        t = (fr['frame'] - f0) * trk.FRAME_PERIOD
        cur = []
        for tid, g in df.groupby('id'):
            g = g.sort_values('t')
            if g.t.iloc[0] <= t <= g.t.iloc[-1]:
                cur.append((int(tid), float(np.interp(t, g.t, g.x)), float(np.interp(t, g.t, g.y)), 0.0))
        truth.append(cur)
    return truth


def score(est, truth, bins=(0, 2, 3, 4, 5, 6, 8, 12, 20)):
    """Couverture, erreurs distance / cote par tranche de distance, fausses pistes, IDs."""
    n_truth = n_cov = n_false = 0
    err = []                                   # (distance vraie, erreur radiale, erreur laterale)
    ids_per_target = {}
    for e, g in zip(est, truth):
        n_truth += len(g)
        if not e:
            continue
        if not g:
            n_false += len(e)
            continue
        cost = np.array([[np.hypot(a[1] - b[1], a[2] - b[2]) for b in g] for a in e])
        rows, cols = linear_sum_assignment(cost)
        matched = set()
        for i, j in zip(rows, cols):
            if cost[i, j] > MATCH_DIST:
                continue
            matched.add(i)
            n_cov += 1
            tx, ty = g[j][1], g[j][2]
            th = np.arctan2(tx, ty)
            dx, dy = e[i][1] - tx, e[i][2] - ty
            err.append((np.hypot(tx, ty), dx * np.sin(th) + dy * np.cos(th),
                        dx * np.cos(th) - dy * np.sin(th)))
            ids_per_target.setdefault(g[j][0], set()).add(e[i][0])
        n_false += len(e) - len(matched)
    err = np.array(err) if err else np.zeros((0, 3))
    table = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (err[:, 0] >= lo) & (err[:, 0] < hi)
        if m.sum() >= 5:
            table.append((lo, hi, int(m.sum()),
                          float(np.sqrt(np.mean(err[m, 1] ** 2))),
                          float(np.sqrt(np.mean(err[m, 2] ** 2)))))
    return {
        'couverture_%': 100.0 * n_cov / max(n_truth, 1),
        'fausses_pistes_trames': n_false,
        'ids_par_cible': float(np.mean([len(v) for v in ids_per_target.values()])) if ids_per_target else 0.0,
        'erreur_par_distance': table,     # (de, a, n, rms distance m, rms cote m)
    }


def report(s, title=''):
    lines = [f'== {title}',
             f'couverture {s["couverture_%"]:.0f} % | fausses pistes {s["fausses_pistes_trames"]} trames'
             f' | identifiants par cible {s["ids_par_cible"]:.1f} (ideal 1)',
             '  distance     n   erreur distance   erreur cote (RMS)']
    for lo, hi, n, er, el in s['erreur_par_distance']:
        lines.append(f'  {lo:>2}-{hi:<2} m  {n:5d}      {er*100:5.0f} cm        {el*100:5.0f} cm')
    return '\n'.join(lines)


def stats_without_truth(frames, prof):
    """Sans reference : combien de pistes, combien de temps, et ou."""
    est = run_chain(frames, prof)
    ids = {}
    for e in est:
        for tid, x, y, *_ in e:
            ids.setdefault(tid, []).append(np.hypot(x, y))
    lines = [f'{len(frames)} trames ({len(frames) * trk.FRAME_PERIOD:.0f} s), '
             f'piste presente {100 * np.mean([bool(e) for e in est]):.0f} % du temps, '
             f'plusieurs pistes {sum(len(e) > 1 for e in est)} trames, {len(ids)} identifiants']
    for tid, d in ids.items():
        lines.append(f'  #{tid}: {len(d) * trk.FRAME_PERIOD:5.1f} s, distance {min(d):.1f}-{max(d):.1f} m')
    return '\n'.join(lines)
