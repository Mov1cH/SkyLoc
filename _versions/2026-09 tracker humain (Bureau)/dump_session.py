import glob
import os
import pickle
import numpy as np

# Trouver le dernier fichier enregistré
files = sorted(glob.glob("session_*.pkl"))
if not files:
    print("Aucun fichier session_*.pkl trouvé.")
    exit()

last_file = files[-1]
print(f"Analyse de {last_file}...\n")

with open(last_file, "rb") as f:
    frames = pickle.load(f)

print(f"Total trames capturées : {len(frames)}")

# Détection des trames suspectes (plus de 1 amas, ou points anormaux)
print("\n--- ÉCHANTILLON DES ANOMALIES DÉTECTÉES ---")
anomalies_affichees = 0

for fr in frames:
    pts = fr['points']
    if len(pts) == 0:
        continue

    # Filtrage de la zone active
    mask = (pts[:, 1] >= 1.2) & (pts[:, 1] <= 12.0) & (pts[:, 4] >= 8.0)
    pts_zone = pts[mask]

    # Détection si dispersion étrange ou cibles multiples suspectes
    if len(pts_zone) > 0:
        x, y, vr, snr = pts_zone[:, 0], pts_zone[:, 1], pts_zone[:, 3], pts_zone[:, 4]
        
        # Cas suspect : cible quasi immobile avec fort SNR ou cibles très éclatées
        dist_spread = np.max(y) - np.min(y)
        if dist_spread > 1.5 or (len(pts_zone) >= 3 and np.mean(np.abs(vr)) < 0.10):
            print(f"Trame #{fr['frame_num']} | Points valides: {len(pts_zone)}")
            for p in pts_zone:
                print(f"  -> X: {p[0]:5.2f}m | Y: {p[1]:5.2f}m | Vr: {p[3]:5.2f}m/s | SNR: {p[4]:4.1f}dB")
            print("-" * 50)
            anomalies_affichees += 1
            if anomalies_affichees >= 6:
                break

if anomalies_affichees == 0:
    print("Aucune incohérence flagrante trouvée selon ces critères. Voici un extrait de 3 trames actives :")
    for fr in frames[:100]:
        if len(fr['points']) >= 2:
            print(f"Trame #{fr['frame_num']} : {len(fr['points'])} points bruts")
            for p in fr['points'][:3]:
                print(f"  -> X: {p[0]:5.2f}m | Y: {p[1]:5.2f}m | Vr: {p[3]:5.2f}m/s | SNR: {p[4]:4.1f}dB")
            anomalies_affichees += 1
            if anomalies_affichees >= 3:
                break