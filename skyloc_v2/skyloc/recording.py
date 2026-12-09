"""Enregistrements : format .npz (pas de pickle), plus lecture des anciens formats
(session_*.pkl et debug_*/points.csv de human_tracker.py)."""
import json
import os

import numpy as np


def save(path, frames, meta=None):
    nums = np.array([f['frame'] for f in frames], dtype=np.int64)
    counts = np.array([len(f['points']) for f in frames], dtype=np.int32)
    pts = (np.concatenate([f['points'] for f in frames]) if frames and counts.sum()
           else np.zeros((0, 5)))
    extra = {}
    hm = [(i, f['heatmap']) for i, f in enumerate(frames) if f.get('heatmap') is not None]
    if hm and len({len(h) for _, h in hm}) == 1:              # cartes distance-vitesse, meme taille
        extra = {'heatmap_idx': np.array([i for i, _ in hm], dtype=np.int64),
                 'heatmap': np.stack([h for _, h in hm]).astype(np.uint16)}
    np.savez_compressed(path, frame=nums, count=counts, points=pts.astype(np.float32),
                        meta=json.dumps(meta or {}), **extra)
    return path


def load(path):
    """Renvoie (liste de trames, meta)."""
    if path.endswith('.npz'):
        d = np.load(path, allow_pickle=False)
        idx = np.concatenate([[0], np.cumsum(d['count'])])
        pts = d['points'].astype(float)
        frames = [{'frame': int(n), 'points': pts[idx[i]:idx[i + 1]]}
                  for i, n in enumerate(d['frame'])]
        if 'heatmap' in d.files:
            for i, h in zip(d['heatmap_idx'], d['heatmap']):
                frames[int(i)]['heatmap'] = h
        return frames, json.loads(str(d['meta']))
    if path.endswith('.csv') or os.path.isdir(path):
        import pandas as pd
        f = os.path.join(path, 'points.csv') if os.path.isdir(path) else path
        df = pd.read_csv(f)
        frames = [{'frame': int(n), 'points': g[['x', 'y', 'z', 'v', 'snr']].to_numpy(float)}
                  for n, g in df.groupby('frame')]
        return _fill_gaps(frames), {'source': f, 'note': 'x deja inverse (X_SIGN=-1)'}
    if path.endswith('.pkl'):
        # ancien format : uniquement nos propres enregistrements (pickle = code executable)
        import pickle
        with open(path, 'rb') as fh:
            old = pickle.load(fh)
        return [{'frame': int(f['frame_num']), 'points': np.asarray(f['points'], float)}
                for f in old], {'source': path, 'note': 'x deja inverse (X_SIGN=-1)'}
    raise ValueError(f'format inconnu : {path}')


def _fill_gaps(frames):
    """Les CSV de debug n'ont pas de ligne pour les trames sans point : on les recree."""
    if not frames:
        return frames
    have = {f['frame']: f for f in frames}
    return [have.get(n, {'frame': n, 'points': np.zeros((0, 5))})
            for n in range(frames[0]['frame'], frames[-1]['frame'] + 1)]
