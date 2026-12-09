"""Simulateur calibre sur les essais reels du 05/11/2026 (AWR1843BOOST, couloir + salle).

Ce qu'il reproduit (et que l'ancien banc ne faisait pas) :
  - SNR qui baisse avec la distance (37 dB a 1.5 m, ~27 dB a 3.5 m, ~18 dB a 6 m) -> moins
    de points au loin, et plus aucun sous le seuil CFAR
  - erreur d'angle COHERENTE sur plusieurs trames (multi-trajets) + bruit par point
  - Doppler ~0 quand la cible se deplace de cote
  - echos sur un mur (point miroir, meme vitesse), decor immobile, bruit pres du radar
  - arrets et demi-tours progressifs (pas de teleportation)
Chaque trame est accompagnee de la verite terrain.
"""
import numpy as np

CFAR_DB = 13.0


def _snr(r, offset_db, rng):
    return 37.0 + offset_db - 30 * np.log10(np.maximum(r, 0.3) / 1.5) + rng.normal(0, 3)


def corridor_walk(t):
    """Allers-retours 1 -> 5.5 m dans un couloir, demi-tours et arret progressifs,
    un passage en zigzag. Renvoie position, vitesse."""
    T = 12.0                                   # un aller-retour
    k = (t % T) / T
    y = 1.0 + 4.5 * (1 - np.cos(2 * np.pi * k)) / 2
    vy = 4.5 * np.pi / T * np.sin(2 * np.pi * k)
    x, vx = 0.3, 0.0
    if 24 <= t < 36:                           # zigzag
        x = 0.3 + 0.7 * np.sin(2 * np.pi * (t - 24) / 3)
        vx = 0.7 * 2 * np.pi / 3 * np.cos(2 * np.pi * (t - 24) / 3)
    return np.array([x, y]), np.array([vx, vy])


def drone_orbit(t):
    """Cercle de 1.5 m autour de (0, 3.5) a ~1.1 m/s (portee de detection reelle ~3-4 m),
    vol stationnaire t = 20-24 s."""
    w, R, cy = 0.75, 1.5, 3.5
    tt = t if t < 20 else max(20.0, t - 4)
    a = w * tt
    p = np.array([R * np.cos(a), cy + R * np.sin(a)])
    v = np.zeros(2) if 20 <= t < 24 else np.array([-R * w * np.sin(a), R * w * np.cos(a)])
    return p, v


SCENARIOS = {
    # nom : (trajectoire, hauteur, points/trame a 1.5 m, decalage SNR dB, dispersion Doppler)
    'couloir': (corridor_walk, 0.0, 5.0, 0.0, 0.4),
    'drone': (drone_orbit, 0.0, 2.0, -6.0, 0.3),   # essai 05/11 : pas de dispersion helices, vol a hauteur radar
}


def simulate(name='couloir', duration=48.0, seed=0, wall_x=1.3, dt=0.05):
    rng = np.random.default_rng(seed)
    traj, alt, n0, off, spread = SCENARIOS[name]
    frames, truth = [], []
    bias = 0.0
    walls = [(wx, 9.0) for wx in np.linspace(-2.5, 2.5, 7)] + [(wall_x + 0.1, y) for y in (3.0, 5.4)]
    for f in range(int(duration / dt)):
        t = f * dt
        p, v = traj(t)
        r = np.hypot(*p)
        th = np.arctan2(*p)
        vr = p @ v / r
        moving = np.hypot(*v) > 0.1
        bias = 0.9 * bias + rng.normal(0, np.radians(8) * np.sqrt(1 - 0.81))   # erreur coherente
        pts = []
        lam = n0 * (1.5 / max(r, 0.5)) ** 1.5 * (1.0 if moving else 0.35)
        for _ in range(rng.poisson(lam)):
            snr = _snr(r, off, rng)
            if snr < CFAR_DB:
                continue
            rr = r + rng.normal(0, 0.08) + rng.normal(0, 0.12)
            a = th + bias + rng.normal(0, np.radians(6))
            vv = vr + (rng.normal(0, spread) if moving else rng.normal(0, 0.02))
            z = alt + rng.normal(0, 0.3)
            pts.append([rr * np.sin(a), rr * np.cos(a), z, vv, snr])
            if name == 'couloir' and moving and rng.random() < 0.12:      # echo sur le mur
                gx = 2 * wall_x - rr * np.sin(a)
                pts.append([gx, rr * np.cos(a) + 0.2, z, vv, snr - 6])
        for wx, wy in walls:                                                  # decor immobile
            if rng.random() < 0.5:
                pts.append([wx + rng.normal(0, .05), wy + rng.normal(0, .05), 0.2, 0.0,
                            rng.uniform(12, 20)])
        for _ in range(rng.poisson(0.7)):                                     # bruit proche
            rr, a = rng.uniform(0.5, 3), rng.uniform(-1, 1)
            pts.append([rr * np.sin(a), rr * np.cos(a), rng.normal(0, 1), rng.normal(0, 1.5),
                        rng.uniform(10, 14)])
        frames.append({'frame': f, 'points': np.array(pts) if pts else np.zeros((0, 5))})
        truth.append([(1, float(p[0]), float(p[1]), float(alt))])
    return frames, truth
