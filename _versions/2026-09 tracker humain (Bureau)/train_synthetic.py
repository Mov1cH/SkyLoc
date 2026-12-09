"""
train_synthetic.py - Génération de données radar synthétiques
et entraînement d'un modèle local pour human_tracker.py
"""

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split

# Reproductibilité
np.random.seed(42)
N_SAMPLES = 2000

# =====================================================================
#  1. MODÉLISATION PHYSIQUE DES CLASSES RADAR
# =====================================================================

# CLASSE 1 : HUMAIN (marche, balancement membres, surface étendue)
human_nb_pts = np.random.randint(4, 25, N_SAMPLES)
human_snr = np.random.normal(loc=16.0, scale=3.5, size=N_SAMPLES).clip(9.0, 35.0)
human_vr = np.random.uniform(0.3, 1.8, N_SAMPLES)
human_vr_std = np.random.uniform(0.15, 0.65, N_SAMPLES)  # Micro-Doppler des bras/jambes
human_spread_x = np.random.uniform(0.15, 0.45, N_SAMPLES)
human_spread_y = np.random.uniform(0.15, 0.45, N_SAMPLES)

X_human = np.column_stack([
    human_nb_pts, human_snr, human_vr, human_vr_std, human_spread_x, human_spread_y
])
y_human = np.array(['HUMAIN'] * N_SAMPLES)

# CLASSE 2 : BRUIT / ÉCHOS PARASITES (rebonds isolés, tables, multipath)
clutter_nb_pts = np.random.randint(1, 4, N_SAMPLES)
clutter_snr = np.random.normal(loc=9.5, scale=1.5, size=N_SAMPLES).clip(8.0, 14.0)
clutter_vr = np.random.uniform(0.0, 0.25, N_SAMPLES)
clutter_vr_std = np.random.uniform(0.01, 0.08, N_SAMPLES)  # Pas de micro-Doppler
clutter_spread_x = np.random.uniform(0.01, 0.10, N_SAMPLES)  # Très ponctuel
clutter_spread_y = np.random.uniform(0.01, 0.10, N_SAMPLES)

X_clutter = np.column_stack([
    clutter_nb_pts, clutter_snr, clutter_vr, clutter_vr_std, clutter_spread_x, clutter_spread_y
])
y_clutter = np.array(['BRUIT'] * N_SAMPLES)

# CLASSE 3 : DRONE (cible compacte, vitesse rapide, fort micro-Doppler des hélices)
drone_nb_pts = np.random.randint(2, 9, N_SAMPLES)
drone_snr = np.random.normal(loc=14.0, scale=3.0, size=N_SAMPLES).clip(9.0, 25.0)
drone_vr = np.random.uniform(0.8, 4.0, N_SAMPLES)
drone_vr_std = np.random.uniform(0.70, 2.50, N_SAMPLES)  # Pales en rotation rapide
drone_spread_x = np.random.uniform(0.05, 0.25, N_SAMPLES)
drone_spread_y = np.random.uniform(0.05, 0.25, N_SAMPLES)

X_drone = np.column_stack([
    drone_nb_pts, drone_snr, drone_vr, drone_vr_std, drone_spread_x, drone_spread_y
])
y_drone = np.array(['DRONE'] * N_SAMPLES)

# =====================================================================
#  2. ENTRAÎNEMENT DU MODÈLE
# =====================================================================
X = np.vstack([X_human, X_clutter, X_drone])
y = np.concatenate([y_human, y_clutter, y_drone])

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

clf = RandomForestClassifier(n_estimators=100, max_depth=8, random_state=42)
clf.fit(X_train, y_train)

# Évaluation rapide
y_pred = clf.predict(X_test)
print("[PERFORMANCE DU MODÈLE]")
print(classification_report(y_test, y_pred))

# Sauvegarde locale
OUTPUT_FILE = 'human_model.joblib'
joblib.dump(clf, OUTPUT_FILE)
print(f"[SUCCÈS] Modèle local sauvegardé sous '{OUTPUT_FILE}'.")