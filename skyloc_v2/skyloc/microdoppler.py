"""Signature des helices dans la carte distance-vitesse (TLV 5) de l'AWR1843.

Pourquoi : le nuage de points ne montre pas les helices (une seule case Doppler par cible,
essai du 05/11). La carte complete, elle, contient toute l'energie a chaque distance.

Physique : le bout d'une pale va a plusieurs dizaines de m/s, bien au-dela de la vitesse max
du radar (+/-6 m/s en profil drone_doppler). Son echo se REPLIE et s'etale sur TOUT l'axe
Doppler, a la distance du drone. Une personne, elle, ne s'etale que de quelques m/s autour de sa
vitesse (bras, jambes), un oiseau encore moins.

Indice par piste : sur chaque ligne de distance proche de la piste, mediane de l'excès au-dessus du
bruit des cases Doppler LOIN de la vitesse de la cible (au-dela de V_LIMB), en nombre de
dispersions du bruit ; on garde la meilleure ligne. ~0 pour une personne (son etalement est exclu),
~1,5 a 3 pour des helices. La mediane ignore un pic isole (lobe secondaire d'une cible forte) : seul
un etalement LARGE BANDE la fait monter.
La fenetre exclue est symetrique (+v et -v) : le resultat ne depend pas du sens de l'axe Doppler.

Echelle : la carte est en log2 de l'amplitude ; on ne compare que des ecarts au bruit, normalises
par leur dispersion (MAD) : aucun facteur d'echelle a connaitre.

A VERIFIER sur la carte (README) : l'ordre des cases (distance puis Doppler) et la vitesse nulle en
case 0 (d'ou le fftshift). Si une personne qui marche n'apparait pas a sa distance dans
`python run.py heatmap ...`, inverser HEATMAP_DOPPLER_MAJOR.
"""
import math

import numpy as np

C = 3e8
LAM = C / 77e9
HEATMAP_DOPPLER_MAJOR = False   # False : [distance][Doppler] (demo Out-Of-Box SDK 3.x)

V_LIMB = 2.5          # m/s : etalement max d'un corps (bras, jambes) autour de sa vitesse
ZERO_BINS = 1         # cases autour de la vitesse nulle ignorees (residu du fouillis immobile)
RANGE_HALF = 2        # cases de distance de part et d'autre de la piste (+/- ~17 cm)


# ---------------------------------------------------------------- geometrie
class Geometry:
    """Dimensions et pas de la carte, lus dans la configuration envoyee a la carte."""

    def __init__(self, n_range, n_doppler, range_res, vel_res):
        self.n_range, self.n_doppler = int(n_range), int(n_doppler)
        self.range_res, self.vel_res = float(range_res), float(vel_res)

    @property
    def size(self):
        return self.n_range * self.n_doppler

    def velocities(self):
        """Vitesse de chaque colonne apres fftshift (m/s)."""
        return (np.arange(self.n_doppler) - self.n_doppler // 2) * self.vel_res

    def __repr__(self):
        return (f'Geometry({self.n_range} x {self.n_doppler}, {self.range_res * 100:.1f} cm, '
                f'{self.vel_res:.2f} m/s)')


def geometry_from_cfg(text):
    """Lit profileCfg / frameCfg / chirpCfg d'un .cfg (texte). None si la carte n'est pas demandee."""
    prof = frame = gui = None
    n_chirps = 0
    for line in text.splitlines():
        p = line.split()
        if not p:
            continue
        if p[0] == 'profileCfg':
            prof = p
        elif p[0] == 'frameCfg':
            frame = p
        elif p[0] == 'chirpCfg':
            n_chirps += 1
        elif p[0] == 'guiMonitor':
            gui = p
    # guiMonitor <sous-trame> <points> <logMagRange> <bruit> <distance-azimut> <DISTANCE-VITESSE> <stats>
    if not (prof and frame and gui) or len(gui) < 8 or gui[6] != '1':
        return None
    idle, ramp, slope = float(prof[3]), float(prof[5]), float(prof[8])
    n_adc, fs_ksps = int(prof[10]), float(prof[11])
    loops = int(frame[3])
    n_tx = max(1, int(frame[2]) - int(frame[1]) + 1) if len(frame) > 2 else max(1, n_chirps)
    n_range = 1 << math.ceil(math.log2(n_adc))
    range_res = C * fs_ksps * 1e3 / (2 * slope * 1e12 * n_range)
    t_loop = n_tx * (idle + ramp) * 1e-6
    vel_res = LAM / (2 * loops * t_loop)
    return Geometry(n_range, loops, range_res, vel_res)


def to_matrix(raw, geo):
    """Carte brute (uint16 a plat) -> matrice float [distance, Doppler], vitesse nulle au centre."""
    a = np.asarray(raw)
    if a.size != geo.size:
        return None
    m = a.reshape(geo.n_doppler, geo.n_range).T if HEATMAP_DOPPLER_MAJOR \
        else a.reshape(geo.n_range, geo.n_doppler)
    return np.fft.fftshift(m.astype(float), axes=1)


# ---------------------------------------------------------------- indice helices
def _noise(m):
    """Bruit par colonne (mediane sur les distances) et dispersion globale (MAD)."""
    col = np.median(m, axis=0)
    resid = m - col
    mad = 1.4826 * np.median(np.abs(resid - np.median(resid))) + 1e-9
    return col, mad


def prop_signature(m, geo, r, vr, noise=None):
    """Indice helices a la distance r (en dispersions du bruit, ~0 sans helices).
    None si la distance est hors de la carte ou s'il ne reste aucune case loin de la cible."""
    i = int(round(r / geo.range_res))
    if not 0 <= i < geo.n_range:
        return None
    col, mad = noise if noise is not None else _noise(m)
    v = geo.velocities()
    far = ((np.abs(v - vr) > V_LIMB) & (np.abs(v + vr) > V_LIMB)
           & (np.abs(v) > ZERO_BINS * geo.vel_res + 1e-9))
    if far.sum() < 4:
        return None
    rows = m[max(0, i - RANGE_HALF):min(geo.n_range, i + RANGE_HALF + 1)]
    z = (rows[:, far] - col[far]) / mad
    return float(np.median(z, axis=1).max())


def track_signatures(raw, geo, tracks):
    """{id de piste: indice helices} pour une trame. {} si pas de carte ou carte illisible."""
    if raw is None or geo is None or not tracks:
        return {}
    m = to_matrix(raw, geo)
    if m is None:
        return {}
    noise = _noise(m)
    out = {}
    for t in tracks:
        s = prop_signature(m, geo, t.range, t.vr_pred(), noise)
        if s is not None:
            out[t.id] = s
    return out


# ---------------------------------------------------------------- simulation (tests, demo)
def sim_heatmap(geo, targets, rng, q=8):
    """Carte synthetique realiste : bruit complexe gaussien, amplitude en log2 (Q8, uint16).
    targets : [(kind, r, vr, snr_db)], kind = 'personne' | 'drone' | 'point'."""
    shape = (geo.n_range, geo.n_doppler)
    z = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) / math.sqrt(2)
    v = geo.velocities()
    for kind, r, vr, snr_db in targets:
        i = int(round(r / geo.range_res))
        if not 0 <= i < geo.n_range:
            continue
        a = 10 ** (snr_db / 20)
        k = int(np.argmin(np.abs(v - vr)))
        z[i, k] += a                                                 # le corps
        if kind == 'personne':                                       # bras et jambes : +/-2 m/s
            near = np.abs(v - vr) <= 2.0
            z[i, near] += 0.3 * a * np.exp(1j * rng.uniform(0, 2 * np.pi, near.sum()))
        elif kind == 'drone':                                        # helices repliees partout
            z[i, :] += 0.35 * a * np.exp(1j * rng.uniform(0, 2 * np.pi, geo.n_doppler))
            if i + 1 < geo.n_range:
                z[i + 1, :] += 0.2 * a * np.exp(1j * rng.uniform(0, 2 * np.pi, geo.n_doppler))
    mag = np.log2(np.abs(z) + 1e-6) + 20                           # decalage : reste positif
    m = np.clip(np.round(mag * (1 << q)), 0, 65535).astype(np.uint16)
    m = np.fft.ifftshift(m, axes=1)                                  # comme la carte : v=0 en case 0
    return (m.T if HEATMAP_DOPPLER_MAJOR else m).reshape(-1)
