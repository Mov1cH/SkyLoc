"""Liaison avec la carte : detection des ports, envoi de la configuration, decodage des trames.

Format de sortie de la demo Out-Of-Box (mmWave SDK 3.x) :
  entete 40 octets (magic + 8 uint32) puis des TLV.
  TLV 1 : points detectes, 4 float32 par point (x, y, z, vitesse radiale)
  TLV 5 : carte distance-vitesse (si guiMonitor la demande), un uint16 par case, en log2 de
          l'amplitude ; dimensions (cases distance x cases Doppler) a lire dans la configuration
          (skyloc/microdoppler.py). Gardee brute ici dans trame['heatmap'].
  TLV 7 : side info, 2 uint16 par point (SNR, bruit) en 0.1 dB
"""
import struct
import time

import numpy as np

MAGIC = b'\x02\x01\x04\x03\x06\x05\x08\x07'
HEADER_LEN = 40
CFG_BAUD = 115200
DATA_BAUD = 921600


def decode_frame(payload, frame_num, n_tlv, x_sign=1.0, v_sign=1.0):
    """Renvoie {'frame': n, 'points': array (N,5) = x, y, z, v, snr}, plus 'heatmap' (uint16 a plat)
    si la trame contient la carte distance-vitesse."""
    xyzv = np.zeros((0, 4))
    snr = None
    heat = None
    off = 0
    for _ in range(n_tlv):
        if off + 8 > len(payload):
            break
        ttype, tlen = struct.unpack_from('<II', payload, off)
        off += 8
        body = payload[off:off + tlen]
        off += tlen
        if ttype == 1:
            n = len(body) // 16
            xyzv = np.frombuffer(body[:n * 16], dtype='<f4').reshape(n, 4).astype(float)
        elif ttype == 5 and len(body) == tlen and tlen >= 2:
            heat = np.frombuffer(body[:tlen // 2 * 2], dtype='<u2').copy()
        elif ttype == 7:
            n = len(body) // 4
            snr = np.frombuffer(body[:n * 4], dtype='<u2').reshape(n, 2)[:, 0] * 0.1
    n = len(xyzv)
    if snr is None or len(snr) != n:
        snr = np.full(n, 99.0)
    pts = np.column_stack([xyzv, snr]) if n else np.zeros((0, 5))
    if n:
        pts[:, 0] *= x_sign
        pts[:, 3] *= v_sign
    fr = {'frame': int(frame_num), 'points': pts}
    if heat is not None:
        fr['heatmap'] = heat
    return fr


def split_frames(buf, **kw):
    """Decoupe le flux en trames completes. Renvoie (trames, reste)."""
    frames = []
    while True:
        i = buf.find(MAGIC)
        if i < 0:
            return frames, buf[-7:]
        buf = buf[i:]
        if len(buf) < HEADER_LEN:
            return frames, buf
        h = struct.unpack_from('<8I', buf, 8)
        total, frame_num, n_tlv = h[1], h[3], h[6]
        if total < HEADER_LEN or total > 100_000:
            buf = buf[8:]
            continue
        if len(buf) < total:
            return frames, buf
        frames.append(decode_frame(buf[HEADER_LEN:total], frame_num, n_tlv, **kw))
        buf = buf[total:]


def encode_frame(points, frame_num, heatmap=None):
    """Inverse de decode_frame (tests et simulation). heatmap : uint16, n'importe quelle forme."""
    pts = np.asarray(points, float).reshape(-1, 5)
    t1 = pts[:, :4].astype('<f4').tobytes()
    t7 = np.column_stack([np.round(pts[:, 4] * 10), np.zeros(len(pts))]).astype('<u2').tobytes()
    tlvs = struct.pack('<II', 1, len(t1)) + t1 + struct.pack('<II', 7, len(t7)) + t7
    n_tlv = 2
    if heatmap is not None:
        t5 = np.asarray(heatmap).astype('<u2').tobytes()
        tlvs += struct.pack('<II', 5, len(t5)) + t5
        n_tlv = 3
    total = HEADER_LEN + len(tlvs)
    head = MAGIC + struct.pack('<8I', 0x0306, total, 0x1843, frame_num, 0, len(pts), n_tlv, 0)
    return head + tlvs


def find_ports(cfg_port=None, data_port=None):
    """Windows : noms 'Application/User UART' / 'Auxiliary Data Port'.
    macOS / Linux : deux ports 'XDS110' ; le premier = config, le second = donnees."""
    from serial.tools import list_ports
    ports = list(list_ports.comports())
    for p in ports:
        d = f'{p.description} {p.hwid}'.lower()
        if cfg_port is None and ('application/user' in d or 'enhanced com' in d):
            cfg_port = p.device
        if data_port is None and ('auxiliary data' in d or 'standard com' in d):
            data_port = p.device
    xds = sorted(p.device for p in ports
                 if 'xds110' in f'{p.description} {p.hwid}'.lower() and '/tty.' not in p.device)
    if len(xds) >= 2:
        cfg_port = cfg_port or xds[0]
        data_port = data_port or xds[-1]
    return cfg_port, data_port, [(p.device, p.description) for p in ports]


def send_cfg(port, text, log=print):
    """Envoie la config ligne par ligne ; renvoie la liste des lignes refusees."""
    import serial
    bad = []
    with serial.Serial(port, CFG_BAUD, timeout=0.3) as s:
        for line in text.splitlines():
            line = line.strip()
            if not line or line.startswith('%'):
                continue
            s.write((line + '\n').encode())
            time.sleep(0.05)
            resp = s.read(400).decode(errors='ignore')
            if any(k in resp for k in ('rror', 'not recognized', 'nvalid', 'xception', 'failed')):
                bad.append(line)
                log(f'[CFG] REFUSE : "{line}" -> {" ".join(resp.split())}')
    return bad


def stop_sensor(port):
    import serial
    try:
        with serial.Serial(port, CFG_BAUD, timeout=0.3) as s:
            s.write(b'sensorStop\n')
    except Exception:
        pass


def live_source(out_q, stop, cfg_text, cfg_port=None, data_port=None, x_sign=1.0, v_sign=1.0,
                log=print):
    """Thread : configure la carte puis pousse chaque trame decodee dans out_q."""
    import serial
    try:
        cp, dp, seen = find_ports(cfg_port, data_port)
        log('[PORTS] ' + ', '.join(f'{d} ({desc})' for d, desc in seen) or '[PORTS] aucun')
        if not cp or not dp:
            raise RuntimeError('ports de la carte introuvables : carte branchee ? '
                               'sinon donner --cfg-port et --data-port')
        log(f'[PORTS] config={cp} donnees={dp}')
        bad = send_cfg(cp, cfg_text, log)
        log('[CFG] OK' if not bad else f'[CFG] {len(bad)} ligne(s) refusee(s)')
        with serial.Serial(dp, DATA_BAUD, timeout=0.05) as ser:
            ser.reset_input_buffer()
            buf, t0, got = b'', time.time(), 0
            while not stop.is_set():
                buf += ser.read(4096)
                frames, buf = split_frames(buf, x_sign=x_sign, v_sign=v_sign)
                got += len(frames)
                for fr in frames:
                    out_q.put(fr)
                if got == 0 and time.time() - t0 > 3:
                    log('[DATA] aucune trame en 3 s : appuyer sur RESET de la carte et relancer')
                    t0 = time.time() + 1e9
        stop_sensor(cp)
    except Exception as e:
        log(f'[ERREUR] {e}')
    finally:
        stop.set()
