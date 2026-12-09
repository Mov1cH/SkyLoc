"""Profils de cible : TOUS les reglages au meme endroit, un profil par type de cible.

On part d'un besoin (portee, vitesse max, precision) ; la configuration radar est
CALCULEE a partir de ce besoin (radar_config.py), pas ecrite a la main.
Les reglages du suivi viennent des essais reels du 05/11/2026 (salle + couloir).
"""
from dataclasses import dataclass, field, replace
import math


@dataclass(frozen=True)
class RadarNeed:
    max_range: float          # m   : portee souhaitee
    range_res: float          # m   : resolution en distance souhaitee
    max_velocity: float       # m/s : vitesse radiale max sans repliement
    frame_period_ms: float = 50.0
    cfar_db: float = 13.0     # seuil de detection (plus bas = plus de points, plus de bruit)
    static_removal: bool = False  # suppression du fouillis immobile DANS la carte
    fov_az_deg: float = 60.0
    fov_el_deg: float = 45.0
    heatmap: bool = False     # envoyer la carte distance-vitesse (TLV 5) : signature des helices
    max_loops: int = 128      # boucles Doppler max (limite la taille de la carte)


@dataclass(frozen=True)
class Profile:
    name: str
    target: str               # mot affiche dans l'IHM ("Personne", "Drone")
    radar: RadarNeed
    # ---- zone et filtrage des points ----
    roi_x: tuple = (-3.0, 3.0)
    roi_y: tuple = (0.5, 7.0)
    z_range: tuple = (-1.2, 2.5)          # m par rapport au radar (dessous = echo de sol)
    min_snr: float = 10.0                 # dB
    snr_near_range: float = 0.0           # m : plus pres, le seuil SNR monte (+20log10(r0/r)).
                                          # 0 = off : sur l'essai du 05/11 14h34 il coupait la personne
                                          # qui passe de cote pres du radar (mesuree 54 % -> 75 %)
    # ---- decor immobile appris (murs, meubles) ----
    clutter_cell: float = 0.3
    clutter_tau: float = 20.0             # s
    clutter_thr: float = 0.25
    static_v: float = 0.12                # m/s : point considere immobile
    # ---- regroupement ----
    cluster_eps: float = 0.7              # m
    cluster_v_scale: float = 0.25         # m par m/s (Doppler dans le regroupement)
    # ---- filtre de Kalman (mesure en polaire : distance, angle, vitesse radiale) ----
    sigma_range: float = 0.10             # m
    sigma_az_deg: float = 12.0            # mesure en salle : 12-18 deg au-dela de 2 m
    sigma_vr: float = 0.3                 # m/s
    body: float = 0.35                    # m : taille de la cible (le centroide se promene)
    sigma_accel: float = 1.5              # m/s^2
    max_speed: float = 3.0                # m/s
    vel_decay: float = 0.9                # par trame sans mesure (ralentit)
    gate_chi2: float = 11.34              # 99 %, 3 ddl
    # ---- cycle de vie des pistes ----
    birth_min_pts: int = 2
    birth_min_v: float = 0.15             # m/s : une piste ne nait que d'un amas qui BOUGE
    birth_exclusion: float = 1.0          # m
    birth_min_snr: float = 0.0            # dB : SNR mini de l'amas qui cree une piste
    ghost_dr: tuple = (-0.1, 1.5)         # m : echo multi-trajet = un peu PLUS LOIN qu'une vraie piste...
    ghost_dv: float = 0.6                 # m/s : ...a la meme vitesse radiale (essai 05/11 14h39)
    ghost_frames: int = 10                # trames d'affilee pour supprimer une piste fantome
    confirm_hits: int = 4
    tentative_max_miss: int = 3
    lost_after_s: float = 2.0             # piste en mouvement sans mesure
    hold_still_s: float = 4.0             # piste lente/stationnaire sans mesure (reste figee)
    still_speed: float = 0.4              # m/s
    single_pt_max_dist: float = 0.6       # m : un amas d'un seul point loin = echo sur un mur...
    single_pt_k: float = 1.5              # ...seuil elargi avec la distance : k x distance x erreur d'angle
    static_assoc_dist: float = 0.9        # m : amas immobile accepte si la piste va "de cote"
    lateral_vr: float = 0.4               # m/s : vitesse radiale prevue sous laquelle on est "de cote"
    merge_dist: float = 0.8
    max_tracks: int = 6
    # ---- classification ----
    drone_min_alt: float = 1.0            # m au-dessus du radar
    drone_min_spread: float = 1.5         # m/s dispersion Doppler (helices)
    # ---- affichage ----
    smooth_near: float = 0.6              # lissage d'affichage LEGER : le filtre lisse deja ;
    smooth_far: float = 0.6               # un lissage fort au loin ajoutait 0.8 s de retard (essai 05/11)

    @property
    def sigma_az(self):
        return math.radians(self.sigma_az_deg)


HUMAN = Profile(
    name='humain', target='Personne',
    radar=RadarNeed(max_range=9.0, range_res=0.08, max_velocity=4.5, cfar_db=13.0),
)

DRONE = Profile(
    # Recale sur l'essai drone du 05/11 13h55 : drone detecte jusqu'a ~3 m (SNR 14-17 dB),
    # ~1 point / trame, vitesses dans 1 case Doppler (les helices ne sont PAS visibles dans le
    # nuage de points), vol a hauteur du radar. Chirps plus longs (6 m/s max au lieu de 11) :
    # +4 dB de signal, ~+30 % de portee.
    name='drone', target='Drone',
    radar=RadarNeed(max_range=10.0, range_res=0.10, max_velocity=6.0, cfar_db=11.0,
                    static_removal=True, fov_el_deg=60.0),
    roi_x=(-5.0, 5.0), roi_y=(0.5, 10.0), z_range=(-1.0, 8.0),
    min_snr=9.0, snr_near_range=0.0,
    cluster_eps=1.0, cluster_v_scale=0.25,
    sigma_vr=0.5, body=0.3, sigma_accel=6.0, max_speed=8.0, vel_decay=0.97,
    birth_min_pts=1, birth_min_v=0.15, birth_min_snr=16.0, birth_exclusion=0.8, confirm_hits=8,
    hold_still_s=4.0, still_speed=0.5, single_pt_max_dist=0.6, static_assoc_dist=0.6,
    merge_dist=0.6,
    drone_min_alt=1.0,
    drone_min_spread=99.0,   # off : signature d'helices invisible dans le nuage de points
)

DRONE_DOPPLER = replace(
    # Profil drone + carte distance-vitesse complete, pour voir les helices (skyloc/microdoppler.py).
    # La carte passe par la liaison serie a 921600 bauds : 128 x 32 cases = 8 Ko par trame, d'ou
    # 32 boucles au lieu de 64 (-3 dB de signal) et une trame d'environ 150 ms au lieu de 50.
    # confirm_hits ramene a 3 trames pour garder ~0,5 s avant confirmation.
    DRONE, name='drone_doppler',
    radar=replace(DRONE.radar, heatmap=True, max_loops=32),
    confirm_hits=3,
)

PROFILES = {'humain': HUMAN, 'human': HUMAN, 'drone': DRONE, 'drone_doppler': DRONE_DOPPLER}


def get(name, **overrides):
    p = PROFILES[name.lower()]
    return replace(p, **overrides) if overrides else p
