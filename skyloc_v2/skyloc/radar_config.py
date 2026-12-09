"""Calcule la configuration de l'AWR1843BOOST a partir d'un besoin (portee, resolution,
vitesse max) et ecrit le fichier .cfg pour la demo Out-Of-Box du mmWave SDK 3.5/3.6.

Relations utilisees (chirp FMCW, ADC complexe 1x) :
  portee max       Rmax = 0.9 * fs * c / (2 * pente)
  resolution       dR   = c / (2 * B),  B = pente * N / fs   =>  dR = Rmax / (0.9 * N)
  vitesse max      vmax = lambda / (4 * Tboucle),  Tboucle = nTX * (idle + rampe)
  resolution vit.  dv   = lambda / (2 * nBoucles * Tboucle)
"""
from dataclasses import dataclass
import math

C = 3e8
F0 = 77e9
LAM = C / F0

# limites de la carte / du firmware (prudentes)
FS_MAX_KSPS = 10000
SLOPE_MAX = 100.0           # MHz/us
SWEEP_MAX_MHZ = 4000.0      # 77 -> 81 GHz
IDLE_US = 7.0
ADC_START_US = 5.0
RAMP_MARGIN_US = 1.0
CUBE_MAX_BYTES = 512 * 1024  # cube radar en memoire L3 (marge sous la limite de la puce)
N_TX, N_RX = 3, 4           # TX0+TX2 azimut, TX1 elevation -> 12 antennes virtuelles
DATA_BAUD = 921600          # port de donnees de la demo (meme valeur que uart.DATA_BAUD)
UART_MARGIN = 1.5           # la trame doit durer 1,5 x le temps d'envoi sur la liaison serie
POINTS_BYTES = 2000         # place reservee aux points + side info + stats dans une trame


def heatmap_bytes(n_range, n_doppler):
    """Taille de la carte distance-vitesse (TLV 5) : un uint16 par case."""
    return n_range * n_doppler * 2


def min_frame_ms_for_heatmap(n_range, n_doppler):
    """Periode de trame minimale pour que la carte complete passe sur la liaison serie
    (8 bits + start + stop = 10 bits par octet)."""
    t = (heatmap_bytes(n_range, n_doppler) + POINTS_BYTES) * 10 / DATA_BAUD * UART_MARGIN
    return math.ceil(t * 1000 / 10) * 10


@dataclass
class ChirpDesign:
    n_samples: int
    fs_ksps: int
    slope: float            # MHz/us
    idle_us: float
    adc_start_us: float
    ramp_us: float
    n_loops: int
    frame_ms: float
    # performances obtenues
    max_range: float
    range_res: float
    max_velocity: float
    vel_res: float
    duty: float
    warnings: list


def _pow2_ceil(n):
    return 1 << max(4, math.ceil(math.log2(max(n, 16))))


def design(need):
    w = []
    t_chirp_max = LAM / (4 * need.max_velocity * N_TX) * 1e6       # us, par chirp
    n = _pow2_ceil(need.max_range / (0.9 * need.range_res))
    n = min(n, 256)
    while True:
        t_adc_max = t_chirp_max - IDLE_US - ADC_START_US - RAMP_MARGIN_US
        if t_adc_max <= 2:
            raise ValueError('vitesse max trop elevee pour 3 TX : reduire max_velocity')
        fs = math.ceil(n / t_adc_max * 1000 / 100) * 100              # ksps, arrondi 100
        fs = max(fs, 1000)
        if fs <= FS_MAX_KSPS or n <= 64:
            break
        n //= 2
        w.append(f'resolution degradee : {n} echantillons (frequence ADC limitee)')
    fs = min(fs, FS_MAX_KSPS)
    t_adc = n / fs * 1000                                              # us
    slope = 0.9 * fs * 1e3 * C / (2 * need.max_range) / 1e12           # MHz/us
    if slope > SLOPE_MAX:
        slope = SLOPE_MAX
        w.append('pente limitee a 100 MHz/us : portee max plus grande que demandee')
    ramp = math.ceil(ADC_START_US + t_adc + RAMP_MARGIN_US)
    if slope * ramp > SWEEP_MAX_MHZ:
        raise ValueError('bande balayee > 4 GHz : augmenter range_res')
    t_loop = N_TX * (IDLE_US + ramp) * 1e-6
    # boucles : puissance de 2, cube <= limite memoire, occupation <= 50 % de la trame
    loops = 16
    max_loops = min(128, getattr(need, 'max_loops', 128))
    while (loops * 2 * n * N_TX * N_RX * 4 <= CUBE_MAX_BYTES
           and loops * 2 * t_loop * 1e3 <= 0.5 * need.frame_period_ms and loops < max_loops):
        loops *= 2
    frame_ms = need.frame_period_ms
    if getattr(need, 'heatmap', False):
        need_ms = min_frame_ms_for_heatmap(n, loops)
        if need_ms > frame_ms:
            w.append(f'carte distance-vitesse ({heatmap_bytes(n, loops) // 1024} Ko) : trame allongee '
                     f'de {frame_ms:g} a {need_ms} ms pour la liaison serie')
            frame_ms = need_ms
    max_range = 0.9 * fs * 1e3 * C / (2 * slope * 1e12)
    return ChirpDesign(
        n_samples=n, fs_ksps=int(fs), slope=round(slope, 2), idle_us=IDLE_US,
        adc_start_us=ADC_START_US, ramp_us=float(ramp), n_loops=loops,
        frame_ms=frame_ms, max_range=max_range,
        range_res=max_range / (0.9 * n), max_velocity=LAM / (4 * t_loop),
        vel_res=LAM / (2 * loops * t_loop), duty=loops * t_loop * 1e3 / frame_ms,
        warnings=w)


def summary(d):
    s = (f'  {d.n_samples} echantillons a {d.fs_ksps/1000:.1f} Msps, pente {d.slope} MHz/us, '
         f'rampe {d.ramp_us:.0f} us, {d.n_loops} boucles x {N_TX} TX\n'
         f'  portee max {d.max_range:.1f} m | resolution {d.range_res*100:.0f} cm | '
         f'vitesse max +/-{d.max_velocity:.1f} m/s | resolution vitesse {d.vel_res:.2f} m/s | '
         f'occupation trame {d.duty*100:.0f} %')
    for x in d.warnings:
        s += f'\n  ATTENTION : {x}'
    return s


def cfg_text(need, d=None, title=''):
    d = d or design(need)
    ns = d.n_samples
    # moniteurs : (nTranches+1)/2 tranches de 0.64 us doivent tenir dans la rampe utile
    sat_slices = min(127, int(2 * (d.ramp_us - d.adc_start_us) / 0.64) - 1)
    sat_slices -= 1 - sat_slices % 2                                   # impair
    img_slices = min(127, ns // 2 - 1)
    vmax = math.floor(d.max_velocity * 10) / 10
    rmax = math.floor(min(need.max_range, d.max_range) * 10) / 10
    lines = [
        f'% {title} - genere par skyloc/radar_config.py (ne pas modifier a la main :',
        '% changer le besoin dans skyloc/profiles.py puis  python run.py cfg <profil>)',
        '% Demo Out-Of-Box mmWave SDK 3.5/3.6, AWR1843BOOST, 3 TX (2 azimut + 1 elevation), 4 RX',
        *('% ' + x for x in summary(d).split('\n')),
        'sensorStop', 'flushCfg', 'dfeDataOutputMode 1', 'channelCfg 15 7 0', 'adcCfg 2 1',
        'adcbufCfg -1 0 1 1 1',
        f'profileCfg 0 77 {d.idle_us:g} {d.adc_start_us:g} {d.ramp_us:g} 0 0 {d.slope:g} 1 '
        f'{ns} {d.fs_ksps} 0 0 30',
        'chirpCfg 0 0 0 0 0 0 0 1', 'chirpCfg 1 1 0 0 0 0 0 4', 'chirpCfg 2 2 0 0 0 0 0 2',
        f'frameCfg 0 2 {d.n_loops} 0 {d.frame_ms:g} 1 0',
        'lowPower 0 0',
        # guiMonitor : points, logMagRange, bruit, carte distance-azimut, carte DISTANCE-VITESSE, stats
        f'guiMonitor -1 1 0 0 0 {1 if getattr(need, "heatmap", False) else 0} 1',
        f'cfarCfg -1 0 2 8 4 3 0 {need.cfar_db:g} 1',
        f'cfarCfg -1 1 0 4 2 3 1 {need.cfar_db:g} 1',
        'multiObjBeamForming -1 0 0.5',
        f'clutterRemoval -1 {1 if need.static_removal else 0}',
        'calibDcRangeSig -1 0 -5 8 256', 'extendedMaxVelocity -1 0',   # bpmCfg : refuse par la carte
        'lvdsStreamCfg -1 0 0 0',
        'compRangeBiasAndRxChanPhase 0.0 1 0 1 0 1 0 1 0 1 0 1 0 1 0 1 0 1 0 1 0 1 0 1 0',
        'measureRangeBiasAndRxChanPhase 0 1.5 0.2',
        f'CQRxSatMonitor 0 3 4 {sat_slices} 0',
        f'CQSigImgMonitor 0 {img_slices} 4',
        'analogMonitor 0 0',
        f'aoaFovCfg -1 -{need.fov_az_deg:g} {need.fov_az_deg:g} -{need.fov_el_deg:g} {need.fov_el_deg:g}',
        f'cfarFovCfg -1 0 0.3 {rmax:g}',
        f'cfarFovCfg -1 1 -{vmax:g} {vmax:g}',
        'calibData 0 0 0',
        'sensorStart',
    ]
    return '\n'.join(lines) + '\n'
