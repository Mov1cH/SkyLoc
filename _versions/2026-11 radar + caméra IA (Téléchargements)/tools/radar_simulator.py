"""Simulateur de radar : envoie des pistes JSON en UDP a run_live.py.

Utile pour tester la fusion sans le vrai radar, et aussi comme MODELE pour ecrire
la passerelle de votre radar reel (il suffit d'envoyer le meme JSON).

    python tools/radar_simulator.py                         # 2 cibles qui se deplacent
    python tools/radar_simulator.py --fixed 0 10 --id 1     # 1 cible fixe au centre de l'image
                                                           # (pointez le tel sur un drone/une photo)
"""
from __future__ import annotations

import argparse
import json
import math
import socket
import time


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5005)
    ap.add_argument("--rate", type=float, default=10.0, help="mises a jour par seconde")
    ap.add_argument("--fixed", nargs=2, type=float, metavar=("AZ", "EL"),
                    help="une seule piste immobile a cet azimut/elevation (deg)")
    ap.add_argument("--id", type=int, default=1)
    ap.add_argument("--range", type=float, default=250.0)
    args = ap.parse_args()

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    t0 = time.time()
    print(f"Envoi de pistes radar vers {args.host}:{args.port} (Ctrl+C pour arreter)")
    while True:
        t = time.time() - t0
        if args.fixed:
            tracks = [dict(id=args.id, azimuth_deg=args.fixed[0], elevation_deg=args.fixed[1],
                           range_m=args.range, speed_mps=0.0, rcs_m2=0.01)]
        else:
            tracks = [
                # cible 1 : balaye le champ de gauche a droite
                dict(id=1, azimuth_deg=25 * math.sin(t / 6), elevation_deg=12 + 4 * math.sin(t / 3),
                     range_m=300 + 50 * math.sin(t / 10), speed_mps=12.0, rcs_m2=0.01),
                # cible 2 : hors du champ de la camera la moitie du temps
                dict(id=2, azimuth_deg=60 * math.sin(t / 15), elevation_deg=20.0,
                     range_m=900.0, speed_mps=60.0, rcs_m2=5.0),
            ]
        for trk in tracks:
            sock.sendto(json.dumps(trk).encode(), (args.host, args.port))
        time.sleep(1.0 / args.rate)


if __name__ == "__main__":
    main()
