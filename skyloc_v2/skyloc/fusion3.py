"""Fusion a TROIS capteurs : radar AWR1843BOOST + camera/YOLO + audio (STWIN ou autre STM32).

Pourquoi : le radar ne voit un drone qu'a ~3 m et ne le distingue que par l'altitude ; YOLO n'a
jamais vu d'oiseau ; l'audio entend un drone bien plus loin mais ne sait pas OU il est.
Chaque capteur apporte une preuve (en log-odds) ; on les additionne par piste radar, puis on
lisse dans le temps. Aucune dependance a Qt : tout se teste sans materiel.

  python -m skyloc.fusion3 --sim                       demo sans materiel (depuis skyloc_v2)
  python -m skyloc.fusion3 --live --audio-port COM5    radar reel + carte audio

Brancher la camera (ihm_fusion.py) : a chaque image, appeler
    res = fu.update(tracks, dets, audio_link.latest(), time.monotonic(), w, h, hfov_deg)
avec dets = [(classe, conf, x1, y1, x2, y2)], classes YOLO 'person' et 'drone'.

Protocole audio (port serie USB de la carte, ~5 lignes/s, ASCII), voir firmware/PROTOCOLE_AUDIO.md :
    $AUD,<seq>,<p_drone 0..100>,<niveau_dB>,<f0_Hz>
"""
import math
import threading
import time
from dataclasses import dataclass, field

from . import fusion

# --------------------------------------------------------------- reglages (a recaler sur des essais)
PRIOR = -2.0              # log-odds a priori d'une piste : ~12 % que ce soit un drone
TAU_TRACK = 1.5           # s : lissage du score de chaque piste
TAU_AUDIO = 0.5           # s : lissage de la probabilite audio
AUDIO_TIMEOUT = 2.0       # s : sans ligne audio depuis ce temps, l'audio est considere perdu
VERDICT_DRONE = 0.80
VERDICT_PROBABLE = 0.50
ACOUSTIC_ALERT = 0.70     # audio seul au-dessus de ce seuil : « drone entendu, non localise »

W_RADAR_HIGH = 1.5        # piste au-dessus du seuil d'altitude du profil
W_RADAR_LOW = -0.3        # piste basse : plutot une personne ou un echo
W_CAM_DRONE = 1.5         # cadre YOLO « drone » associe a la piste (angle ET distance coherents)...
W_CAM_CONF = 0.9          # ... + 0.9 x logit(confiance YOLO), borne a [-1, 3]
W_CAM_PERSON = -3.0       # cadre « humain » associe a la piste
W_AUDIO = 1.0             # x logit(p audio lissee), borne a [-3, 4], partage entre les pistes
# helices dans la carte distance-vitesse (skyloc/microdoppler.py, profil drone_doppler) :
# indice <= PROP_LO -> W_PROP_NEG, >= PROP_HI -> W_PROP_POS, lineaire entre les deux.
# Cale sur cartes simulees (personne/bruit <= ~1, drone 14-17 dB >= ~1,15) : A RECALER sur votre drone.
PROP_LO, PROP_HI = 0.7, 1.3
W_PROP_NEG, W_PROP_POS = -0.5, 2.5


def prop_llr(s):
    """Indice helices -> preuve (log-odds)."""
    a = clip((s - PROP_LO) / (PROP_HI - PROP_LO), 0.0, 1.0)
    return W_PROP_NEG + a * (W_PROP_POS - W_PROP_NEG)


def logit(p):
    p = min(max(p, 1e-4), 1 - 1e-4)
    return math.log(p / (1 - p))


def sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x))


def clip(x, lo, hi):
    return max(lo, min(hi, x))


# --------------------------------------------------------------- audio
@dataclass
class AudioEvent:
    t: float                 # instant de reception (time.monotonic(), ou temps simule)
    seq: int
    p_drone: float           # 0..1
    level_db: float
    f0_hz: float = 0.0


def parse_audio_line(line, now=None):
    """'$AUD,12,87,-31.5,182' -> AudioEvent ; None si la ligne est invalide."""
    if isinstance(line, bytes):
        line = line.decode('ascii', 'ignore')
    parts = line.strip().split(',')
    if len(parts) != 5 or parts[0] != '$AUD':
        return None
    try:
        seq, pct, level, f0 = int(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
    except ValueError:
        return None
    if not 0.0 <= pct <= 100.0 or f0 < 0:
        return None
    return AudioEvent(time.monotonic() if now is None else now, seq, pct / 100.0, level, f0)


class AudioLink:
    """Lit les lignes $AUD d'une carte audio (STWIN, PSoC 62S4...) en tache de fond.
    port=None : premier port ST (VID 0x0483) ou KitProg3 Infineon/Cypress (VID 0x04B4),
    distinct du radar (Silicon Labs / TI)."""

    VIDS = (0x0483, 0x04B4)

    def __init__(self, port=None, baud=115200):
        self.port, self.baud = port, baud
        self.last = None
        self.lines = self.bad = self.lost = 0
        self._stop = threading.Event()
        self._th = threading.Thread(target=self._run, daemon=True)

    @classmethod
    def find_port(cls):
        from serial.tools import list_ports
        for p in sorted(list_ports.comports(), key=lambda p: p.device):
            if p.vid in cls.VIDS:
                return p.device
        return None

    def start(self):
        self._th.start()
        return self

    def stop(self):
        self._stop.set()

    def latest(self):
        return self.last

    def _run(self):
        import serial
        port = self.port or self.find_port()
        if not port:
            print('[AUDIO] aucune carte audio trouvee (ST ou KitProg3) : donner --audio-port')
            return
        with serial.Serial(port, self.baud, timeout=0.5) as s:
            print(f'[AUDIO] {port} @ {self.baud}')
            while not self._stop.is_set():
                raw = s.readline()
                if not raw:
                    continue
                ev = parse_audio_line(raw)
                if ev is None:
                    self.bad += 1
                    continue
                if self.last is not None and ev.seq > self.last.seq + 1:
                    self.lost += ev.seq - self.last.seq - 1
                self.last, self.lines = ev, self.lines + 1


class SimAudio:
    """Audio simule : p_fn(t) -> probabilite de drone au temps t."""

    def __init__(self, p_fn):
        self.p_fn, self.seq = p_fn, 0

    def at(self, t):
        self.seq += 1
        p = clip(self.p_fn(t) + 0.04 * math.sin(7.3 * t), 0.0, 1.0)
        return AudioEvent(t, self.seq, p, -60 + 40 * p, 180.0 if p > 0.5 else 0.0)


# --------------------------------------------------------------- fusion
@dataclass
class TrackScore:
    id: int
    p: float
    verdict: str                                   # 'DRONE' | 'PROBABLE' | 'cible'
    parts: dict = field(default_factory=dict)      # preuve de chaque capteur (log-odds)


@dataclass
class FusionResult:
    scores: list
    state: str                                     # 'DRONE' | 'PROBABLE' | 'ACOUSTIQUE' | 'RAS'
    audio_p: float
    audio_ok: bool


class ThreeWayFusion:
    def __init__(self, drone_min_alt=1.0):
        self.min_alt = drone_min_alt
        self._L = {}              # id piste -> log-odds lisse
        self._audio_p = 0.0
        self._t = None

    def _dt(self, now):
        dt = 0.05 if self._t is None else clip(now - self._t, 0.0, 1.0)
        self._t = now
        return dt

    def update(self, tracks, dets, audio, now, w=1280, h=720, hfov_deg=70.0, prop=None):
        """tracks : pistes radar confirmees ; dets : cadres YOLO ; audio : AudioEvent ou None ;
        prop : {id de piste: indice helices} (microdoppler.track_signatures), ou None."""
        dt = self._dt(now)
        audio_ok = audio is not None and 0.0 <= now - audio.t <= AUDIO_TIMEOUT
        target_p = audio.p_drone if audio_ok else 0.0
        self._audio_p += (target_p - self._audio_p) * (1 - math.exp(-dt / TAU_AUDIO))

        cam_drone, cam_person = {}, {}
        if dets and tracks:
            cam_drone = fusion.match_boxes(dets, tracks, w, h, hfov_deg, 'drone')
            cam_person = fusion.match_boxes(dets, tracks, w, h, hfov_deg, 'person')
        conf_drone = {id(t): dets[i][1] for i, t in cam_drone.items()}
        is_person = {id(t) for t in cam_person.values()}

        # l'audio ne localise pas : sa preuve est partagee entre les pistes non humaines
        candidates = [t for t in tracks if id(t) not in is_person]
        audio_llr = W_AUDIO * clip(logit(self._audio_p), -3.0, 4.0) if audio_ok else 0.0
        share = audio_llr / len(candidates) if candidates else 0.0

        alpha = 1 - math.exp(-dt / TAU_TRACK)
        scores, alive = [], set()
        for t in tracks:
            parts = {'radar': W_RADAR_HIGH if t.alt > self.min_alt else W_RADAR_LOW,
                     'helices': prop_llr(prop[t.id]) if prop and t.id in prop else 0.0,
                     'cam': 0.0, 'audio': 0.0}
            if id(t) in conf_drone:
                parts['cam'] += W_CAM_DRONE + W_CAM_CONF * clip(logit(conf_drone[id(t)]), -1.0, 3.0)
            if id(t) in is_person:
                parts['cam'] += W_CAM_PERSON
            else:
                parts['audio'] = share
            L = self._L.get(t.id, PRIOR)
            L += (PRIOR + sum(parts.values()) - L) * alpha
            self._L[t.id] = L
            alive.add(t.id)
            p = sigmoid(L)
            verdict = 'DRONE' if p >= VERDICT_DRONE else 'PROBABLE' if p >= VERDICT_PROBABLE else 'cible'
            scores.append(TrackScore(t.id, p, verdict, parts))
        for k in [k for k in self._L if k not in alive]:
            del self._L[k]

        if any(s.verdict == 'DRONE' for s in scores):
            state = 'DRONE'
        elif any(s.verdict == 'PROBABLE' for s in scores):
            state = 'PROBABLE'
        elif self._audio_p >= ACOUSTIC_ALERT:
            state = 'ACOUSTIQUE'
        else:
            state = 'RAS'
        return FusionResult(scores, state, self._audio_p, audio_ok)


# --------------------------------------------------------------- demo / direct
def drone_box(track, w, h, hfov, conf=0.6):
    """Cadre YOLO synthetique autour de la projection d'une piste (demo et tests)."""
    u, v, _ = fusion.project([[track.pos[0], track.pos[1], track.alt]], w, h, hfov)
    size = fusion.focal_px(w, hfov) * fusion.TARGET_SIZE['drone'] / max(track.range, 0.5)
    return ('drone', conf, u[0] - size / 2, v[0] - size / 2, u[0] + size / 2, v[0] + size / 2)


def run_sim(seconds=48.0, verbose=True):
    """Orbite de drone simulee + audio qui monte a partir de 6 s + camera entre 14 et 34 s.
    Renvoie la liste (t, FusionResult)."""
    rt = fusion.RadarTracking('drone')
    fu = ThreeWayFusion(rt.prof.drone_min_alt)
    audio = SimAudio(lambda t: 0.1 if t < 6 else min(0.95, 0.1 + 0.2 * (t - 6)))
    w, h, hfov = 1280, 720, 70.0
    out, last_print = [], -1
    for fr in fusion.sim_frames('drone'):
        t = fr['frame'] * rt.frame_period
        if t > seconds:
            break
        tracks = rt.step(fr['frame'], fr['points'])
        dets = [drone_box(tr, w, h, hfov) for tr in tracks] if 14 <= t <= 34 else []
        res = fu.update(tracks, dets, audio.at(t), t, w, h, hfov)
        out.append((t, res))
        if verbose and int(t) != last_print:
            last_print = int(t)
            best = max(res.scores, key=lambda s: s.p, default=None)
            line = f'{t:5.1f}s  audio {res.audio_p:4.2f}  etat {res.state:<10}'
            if best:
                line += (f'  piste #{best.id} p={best.p:4.2f} {best.verdict:<8} radar '
                         f'{best.parts["radar"]:+.1f} helices {best.parts["helices"]:+.1f} '
                         f'cam {best.parts["cam"]:+.1f} audio {best.parts["audio"]:+.1f}')
            print(line)
    return out


def run_live(a):
    """Radar reel + audio reel (+ helices si profil drone_doppler), affichage texte
    (la camera passe par ihm_fusion.py)."""
    import queue
    from . import microdoppler, profiles, radar_config, uart
    prof = profiles.get(a.profil)
    path = fusion.profile_cfg_path(a.profil)
    text = open(path).read() if path else radar_config.cfg_text(prof.radar, title=f'profil {a.profil}')
    rt = fusion.RadarTracking(a.profil, frame_period=fusion.frame_period_from_cfg(text.splitlines()))
    fu = ThreeWayFusion(rt.prof.drone_min_alt)
    geo = microdoppler.geometry_from_cfg(text)
    print(f'[RADAR] carte distance-vitesse : {geo}' if geo else
          '[RADAR] pas de carte distance-vitesse (profil drone_doppler pour voir les helices)')
    link = AudioLink(a.audio_port).start()
    q, stop = queue.Queue(), threading.Event()
    threading.Thread(target=uart.live_source, daemon=True,
                     args=(q, stop, text, a.cfg_port, a.data_port, a.x_sign, 1.0)).start()
    last = 0.0
    try:
        while True:
            fr = q.get()
            tracks = rt.step(fr['frame'], fr['points'])
            now = time.monotonic()
            prop = microdoppler.track_signatures(fr.get('heatmap'), geo, tracks)
            res = fu.update(tracks, [], link.latest(), now, prop=prop)
            if now - last >= 1.0:
                last = now
                print(f'etat {res.state:<10} audio {res.audio_p:4.2f}'
                      f'{"" if res.audio_ok else " (perdu)"} | '
                      + ' '.join(f'#{s.id}:{s.verdict}({s.p:.2f})'
                                 + (f' helices {prop[s.id]:.2f}' if s.id in prop else '')
                                 for s in res.scores))
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        link.stop()


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description='Fusion radar + camera + audio')
    ap.add_argument('--sim', action='store_true', help='demo sans materiel (defaut)')
    ap.add_argument('--live', action='store_true', help='radar + carte audio reels')
    ap.add_argument('--profil', default='drone')
    ap.add_argument('--audio-port')
    ap.add_argument('--cfg-port')
    ap.add_argument('--data-port')
    ap.add_argument('--x-sign', type=float, default=-1.0)
    a = ap.parse_args(argv)
    if a.live:
        run_live(a)
    else:
        run_sim()


if __name__ == '__main__':
    main()
