"""Faisabilite : a quelle distance l'AWR1843BOOST detecte-t-il une cible, et avec quelle precision ?

Methode RELATIVE, calee sur nos mesures (plus fiable qu'un bilan de liaison theorique dont
on ne connait pas toutes les pertes) :
  - mesure de reference (05/11/2026, couloir) : une personne donne un SNR moyen de ~26 dB
    a 3.5 m (milieu de la plage : pres du radar la cible n'est plus ponctuelle)
  - equation radar : SNR ~ SER / R^4   ->   SNR(R) = SNR_ref + 10 log10(SER/SER_ref) - 40 log10(R/R_ref)
  - detection si SNR > seuil CFAR
  - erreur d'angle d'un point ~ largeur de faisceau / sqrt(2 * SNR lineaire), plafonnee par la
    valeur mesuree en salle (12 deg, multi-trajets), erreur laterale = distance x erreur d'angle
SER (surface equivalente radar) a 77 GHz, ordres de grandeur de la litterature :
  personne ~ 1 m2 (0 dBsm) ; drone type DJI Mavic ~ 0.03 m2 ; mini-drone ~ 0.01 m2
CES VALEURS SONT DES HYPOTHESES : refaire le calcul avec le SNR mesure sur VOTRE drone
(python run.py feasibility --snr 20 --at 2.0 --ser 0.03 : SNR mesure sur le drone a 2 m).
"""
import math

SNR_REF_DB = 26.0       # mesure : personne a 3.5 m (couloir, 05/11)
R_REF = 3.5
SER_REF = 1.0           # m2, personne
BEAMWIDTH_DEG = 14.0    # 8 antennes virtuelles en azimut (2 TX x 4 RX), lambda/2
ANGLE_FLOOR_DEG = 12.0  # erreur par point MESUREE en salle et couloir (multi-trajets)

TARGETS = {'personne': 1.0, 'drone moyen (type Mavic)': 0.03, 'mini-drone (< 250 g)': 0.01}


def snr_db(r, ser, snr_ref=SNR_REF_DB, r_ref=R_REF, ser_ref=SER_REF):
    return snr_ref + 10 * math.log10(ser / ser_ref) - 40 * math.log10(r / r_ref)


def max_range(ser, cfar_db, **kw):
    snr_ref = kw.get('snr_ref', SNR_REF_DB)
    r_ref = kw.get('r_ref', R_REF)
    ser_ref = kw.get('ser_ref', SER_REF)
    return r_ref * 10 ** ((snr_ref + 10 * math.log10(ser / ser_ref) - cfar_db) / 40)


def angle_err_deg(snr):
    lin = 10 ** (snr / 10)
    return max(BEAMWIDTH_DEG / math.sqrt(2 * lin) * 3, ANGLE_FLOOR_DEG)


def table(cfar_db=12.0, ranges=(1, 2, 3, 5, 7, 10, 15, 20), snr_ref=SNR_REF_DB, r_ref=R_REF,
          ser_ref=SER_REF, targets=None):
    targets = targets or TARGETS
    out = [f'Hypotheses : reference {snr_ref:.0f} dB a {r_ref} m pour {ser_ref} m2, seuil {cfar_db} dB',
           '']
    for name, ser in targets.items():
        rmax = max_range(ser, cfar_db, snr_ref=snr_ref, r_ref=r_ref, ser_ref=ser_ref)
        out.append(f'{name} (SER {ser} m2) : portee de detection ~{rmax:.1f} m')
        out.append('   distance   SNR     erreur cote d\'un point (la piste moyenne : ~2x mieux)')
        for r in ranges:
            s = snr_db(r, ser, snr_ref, r_ref, ser_ref)
            if s < cfar_db:
                out.append(f'   {r:5.0f} m  {s:5.0f} dB   non detecte')
            else:
                e = math.radians(angle_err_deg(s)) * r
                out.append(f'   {r:5.0f} m  {s:5.0f} dB   +/-{e*100:4.0f} cm')
        out.append('')
    return '\n'.join(out)
