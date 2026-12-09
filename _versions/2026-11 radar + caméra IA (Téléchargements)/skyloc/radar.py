"""Reception des pistes radar.

Le radar reste l'element central : c'est lui qui detecte et suit les cibles.
On suppose qu'il (ou un petit script passerelle) envoie chaque piste en UDP,
un message JSON par datagramme, par exemple :

    {"id": 12, "range_m": 350.0, "azimuth_deg": 4.2, "elevation_deg": 12.5,
     "speed_mps": 11.0, "rcs_m2": 0.01}

Champs obligatoires : id, azimuth_deg, elevation_deg. Les autres sont optionnels.
Si votre radar a un autre format (serie, TCP, CAN...), il suffit d'ecrire une
passerelle qui convertit vers ce JSON, ou d'adapter `_parse()`.
"""
from __future__ import annotations

import json
import socket
import threading
import time
from dataclasses import dataclass, field


@dataclass
class RadarTrack:
    id: int
    azimuth_deg: float
    elevation_deg: float
    range_m: float | None = None
    speed_mps: float | None = None
    rcs_m2: float | None = None
    last_update: float = field(default_factory=time.time)


class RadarListener:
    """Ecoute les pistes radar en UDP dans un thread d'arriere-plan."""

    def __init__(self, host: str = "0.0.0.0", port: int = 5005, timeout_s: float = 2.0):
        self.host, self.port, self.timeout_s = host, port, timeout_s
        self._tracks: dict[int, RadarTrack] = {}
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> "RadarListener":
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.bind((self.host, self.port))
        self._sock.settimeout(0.5)
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=1)
        self._sock.close()

    @staticmethod
    def _parse(data: bytes) -> RadarTrack | None:
        try:
            msg = json.loads(data.decode("utf-8"))
            return RadarTrack(
                id=int(msg["id"]),
                azimuth_deg=float(msg["azimuth_deg"]),
                elevation_deg=float(msg["elevation_deg"]),
                range_m=_opt(msg.get("range_m")),
                speed_mps=_opt(msg.get("speed_mps")),
                rcs_m2=_opt(msg.get("rcs_m2")),
            )
        except (ValueError, KeyError, TypeError):
            return None

    def _run(self):
        while not self._stop.is_set():
            try:
                data, _ = self._sock.recvfrom(4096)
            except socket.timeout:
                continue
            except OSError:
                break
            trk = self._parse(data)
            if trk is not None:
                with self._lock:
                    self._tracks[trk.id] = trk

    def tracks(self) -> list[RadarTrack]:
        """Pistes actives (les pistes perimees sont supprimees)."""
        now = time.time()
        with self._lock:
            for tid in [t for t, trk in self._tracks.items() if now - trk.last_update > self.timeout_s]:
                del self._tracks[tid]
            return list(self._tracks.values())


def _opt(v):
    return None if v is None else float(v)
