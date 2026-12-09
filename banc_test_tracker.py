"""
banc_test_tracker.py - evalue le tracker de human_tracker.py sur une scene simulee.

Utilisation (dans le dossier des deux fichiers) :
  python banc_test_tracker.py                          -> teste human_tracker.py, 8 graines, moyenne
  python banc_test_tracker.py human_tracker_ref.py     -> teste un autre fichier
  python banc_test_tracker.py "human_tracker (1).py" 3 -> un fichier au nom quelconque, graine 3
"""
import sys, os, importlib.util, numpy as np

path = sys.argv[1] if len(sys.argv) > 1 else 'human_tracker.py'
if not path.endswith('.py'):
    path += '.py'
if not os.path.exists(path):
    sys.exit(f"Fichier introuvable : {path}\nMettez banc_test_tracker.py dans le meme dossier "
             "que le tracker, ou donnez le nom exact du fichier.")
spec = importlib.util.spec_from_file_location('tracker_teste', path)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
seeds = [int(sys.argv[2])] if len(sys.argv) > 2 else list(range(8))
FP = 0.05; N = 900  # 45 s


def person_pos(k, t):
    if k == 0:   # va-et-vient lateral a 6 m, s'arrete 4 s au milieu (t 15-19)
        if 15 <= t < 19: return np.array([0.0, 6.0]), np.zeros(2)
        tt = t if t < 15 else t - 4
        x = 3.5*np.sin(2*np.pi*tt/14); vx = 3.5*2*np.pi/14*np.cos(2*np.pi*tt/14)
        return np.array([x, 6.0]), np.array([vx, 0.0])
    else:        # marche radiale 2 m <-> 10 m, croise la personne 0
        y = 6 + 4*np.sin(2*np.pi*t/18 + 1); vy = 4*2*np.pi/18*np.cos(2*np.pi*t/18 + 1)
        return np.array([0.5, y]), np.array([0.0, vy])



def run(seed):
  rng = np.random.default_rng(seed)
  truth = []
  tracker = mod.Tracker()
  false_frames = 0; covered = np.zeros(2); ids = set()
  for f in range(N):
      t = f*FP; pts = []; tr = []
      for k in range(2):
          p, v = person_pos(k, t); tr.append(p)
          r = np.hypot(*p); th = np.arctan2(p[0], p[1]); vr = (p@v)/r
          moving = np.hypot(*v) > 0.1
          n = rng.poisson(6 if moving else 2)
          for _ in range(n):
              rr = r + rng.normal(0, .12) + rng.normal(0, .15)
              tt = th + rng.normal(0, np.radians(6))
              v_ = vr + (rng.normal(0, .6) if moving else rng.normal(0, .03))
              pts.append([rr*np.sin(tt), rr*np.cos(tt), rng.normal(0.2, .4), v_, rng.uniform(12, 25)*(8/r)**.5+4])
              if moving and rng.random() < .25:   # rebond sol : meme direction, plus loin, sous le sol
                  pts.append([ (rr+0.9)*np.sin(tt), (rr+0.9)*np.cos(tt), -2.2+rng.normal(0,.3), v_, rng.uniform(9,14)])
      for xw in np.linspace(-3, 3, 9):          # mur / meubles fixes
          if rng.random() < .5: pts.append([xw+rng.normal(0,.05), 9.0+rng.normal(0,.05), .3, rng.normal(0,.02), rng.uniform(13,20)])
      for _ in range(rng.poisson(1.5)):          # bruit proche du radar
          rr = rng.uniform(.6, 3); tt = rng.uniform(-1, 1)
          pts.append([rr*np.sin(tt), rr*np.cos(tt), rng.normal(0,1), rng.normal(0,1.5), rng.uniform(10,14.5)])
      pts = np.array(pts) if pts else np.zeros((0,5))
      tracker.step(pts, f)
      conf = [tk for tk in tracker.tracks if tk.confirmed]
      for tk in conf:
          d = [np.hypot(tk.s[0]-p[0], tk.s[1]-p[1]) for p in tr]
          if min(d) > 1.0: false_frames += 1
          else: ids.add(tk.id)
      for k,p in enumerate(tr):
          if any(np.hypot(tk.s[0]-p[0], tk.s[1]-p[1]) < 0.8 for tk in conf): covered[k] += 1
  return covered[0]/N*100, covered[1]/N*100, false_frames, len(ids)

res = []
for sd in seeds:
    r = run(sd)
    res.append(r)
    print(f"graine {sd}: couverture P0 {r[0]:5.1f}%  P1 {r[1]:5.1f}%  "
          f"fausses {r[2]:4d}  IDs {r[3]} (ideal 2)")
if len(res) > 1:
    m = np.mean(res, axis=0)
    print(f"\nMOYENNE {os.path.basename(path)} : couverture P0 {m[0]:.1f}%  P1 {m[1]:.1f}%  "
          f"fausses {m[2]:.0f}  IDs {m[3]:.2f}")
