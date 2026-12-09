"""
train_point_cleaner.py - Entraînement d'un filtre IA point par point
Apprend à distinguer les vrais points corporels des échos parasites.
"""

import glob
import pickle
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

def extract_features(pts):
    """Calcule les descripteurs physiques et contextuels de chaque point."""
    n = len(pts)
    if n == 0:
        return np.zeros((0, 7))

    x, y, vr, snr = pts[:, 0], pts[:, 1], pts[:, 3], pts[:, 4]
    r = np.hypot(x, y)
    theta = np.arctan2(x, y)

    # Contexte global de la trame
    med_vr = np.median(vr)
    med_r = np.median(r)

    # Écart du point par rapport à la moyenne de la trame
    delta_vr = np.abs(vr - med_vr)
    delta_r = r - med_r

    return np.column_stack([x, y, r, theta, vr, snr, delta_vr])

# 1. Chargement de toutes les sessions enregistrées
files = glob.glob("session_*.pkl")
if not files:
    print("[ERREUR] Aucun fichier session_*.pkl trouvé.")
    exit()

X_list, y_list = [], []

for fpath in files:
    with open(fpath, 'rb') as f:
        frames = pickle.load(f)
    for fr in frames:
        pts = fr['points']
        if len(pts) < 2:
            continue
        
        feats = extract_features(pts)
        
        # Étiquetage automatique basé sur la réalité physique observée :
        # - Vrai corps : dans la zone utile de marche avec fort signal
        # - Écho : mur latéral (|X| > 2.0), mur du fond (Y > 3.3) ou faible SNR
        labels = np.zeros(len(pts), dtype=int)
        for i, p in enumerate(pts):
            px, py, psnr = p[0], p[1], p[4]
            is_echo_wall = (abs(px) > 2.0) or (py > 3.3 and psnr < 22.0)
            is_close_parasite = py < 1.1
            
            if not is_echo_wall and not is_close_parasite and psnr >= 13.0:
                labels[i] = 1  # Point valide (signal)
            else:
                labels[i] = 0  # Écho parasite / bruit
                
        X_list.append(feats)
        y_list.append(labels)

X = np.vstack(X_list)
y = np.concatenate(y_list)

print(f"[DATA] {len(X)} points extraits ({np.sum(y == 1)} signaux, {np.sum(y == 0)} échos)")

# 2. Entraînement
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
clf = RandomForestClassifier(n_estimators=50, max_depth=10, random_state=42, n_jobs=-1)
clf.fit(X_train, y_train)

print("\n[PERFORMANCES DU FILTRE POINT]")
print(classification_report(y_test, clf.predict(X_test), target_names=['ÉCHO', 'CORPS']))

joblib.dump(clf, 'point_cleaner.joblib')
print("[SUCCÈS] Filtre IA sauvegardé sous 'point_cleaner.joblib'.")