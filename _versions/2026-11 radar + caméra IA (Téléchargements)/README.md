# Skyloc — Détection de drones : radar + caméra IA

Le **radar est le capteur principal** : il détecte et suit les cibles. La **caméra (téléphone)** sert
à **valider** chaque piste radar grâce à un réseau de neurones (YOLO) entraîné à reconnaître
**drone / oiseau / avion / hélicoptère**. Si la cible est un drone, une alerte s'affiche à l'écran
(bandeau rouge clignotant + son + capture + journal CSV).

```
 RADAR ──pistes (az, el, distance) en UDP──┐
                                          ▼
                     ┌─────────── run_live.py ───────────┐
 TÉLÉPHONE ─vidéo──▶ │ 1. projette chaque piste dans     │
 (IP Webcam,         │    l'image (geometry.py)          │
  DroidCam...)       │ 2. IA YOLO : plein champ + ZOOM   │
                     │    sur la zone radar (detector.py)│
                     │ 3. vote sur N images (fusion.py)  │
                     │    → DRONE CONFIRMÉ / PAS UN DRONE│
                     │ 4. alerte écran + son (ui, alerts)│
                     └───────────────────────────────────┘
```

**Pourquoi c'est malin :** un drone à 300 m fait ~10 pixels dans l'image entière — trop petit
pour l'IA. Comme le radar dit *où* regarder, on recadre l'image autour de la piste et on
l'agrandit avant l'analyse (« zoom guidé par le radar »). La caméra lève aussi les fausses
alarmes du radar (oiseaux ++), et une détection caméra sans piste radar ne donne qu'une
alerte de niveau inférieur.

## ⚡ Test rapide avec la webcam du PC (5 min)

1. Installer **Python 3.12** ([python.org](https://www.python.org/downloads/), cocher *Add python.exe to PATH*).
2. Double-cliquer **`1_INSTALLER.bat`** (une seule fois, ~5-10 min).
3. Double-cliquer **`2_TEST_WEBCAM.bat`** puis montrer à la webcam une **photo ou vidéo de drone**
   (sur l'écran du téléphone par exemple) → boîte rouge `drone 0.xx` + bandeau orange.
   Une photo d'oiseau / d'avion → boîte verte / bleue, pas d'alerte.
4. Variante **`3_TEST_WEBCAM_AVEC_RADAR_SIMULE.bat`** : un faux radar signale une cible au centre
   de l'image (cercle `R#1`). Photo de drone dans le cercle → **ALERTE DRONE CONFIRMÉ** + bip ;
   photo d'oiseau → `PAS UN DRONE (oiseau)`.

Touches : `q` quitter · `f` plein écran · `s` capture. Le modèle entraîné est fourni
(`runs/skyloc/train/weights/best.pt`), pas besoin de réentraîner. Sans carte NVIDIA, ça tourne
sur le processeur (plus lent mais fonctionnel).

## Installation

Python 3.12 et un GPU NVIDIA sont recommandés (testé sur RTX 4070).

```bash
python -m venv .venv
```
```bash
.venv\Scripts\activate
```
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
```
```bash
pip install -r requirements.txt
```

## Partie machine learning (4 étapes)

| Étape | Commande | Rôle |
|---|---|---|
| 1 | `python scripts/01_download_datasets.py` | télécharge les données (~5 Go, aucune clé API) |
| 2 | `python scripts/02_build_dataset.py` | fusionne, remappe les classes, découpe train/val/test |
| 3 | `python scripts/03_train.py` | entraîne YOLO11 (transfer learning depuis COCO) |
| 4 | `python scripts/04_evaluate.py` | mAP par classe + précision/rappel « drone ou pas » |

### Datasets utilisés

| Source | Contenu | Licence |
|---|---|---|
| [athkot/drone-vs-bird-synthetic-10k](https://huggingface.co/datasets/athkot/drone-vs-bird-synthetic-10k) | ~10k images **synthétiques**, les 4 classes | CC-BY-4.0 |
| [Open Images V6](https://storage.googleapis.com/openimages/web/index.html) | photos **réelles** d'oiseaux, avions, hélicos (sans dessins ni « groupes ») | CC-BY-4.0 / CC-BY-2.0 |
| [Seraphim drone dataset](https://huggingface.co/datasets/lgrzybowski/seraphim-drone-detection-dataset) | photos **réelles** de drones (1 lot ≈ 20k images, on en garde 8k) | CC-BY-4.0 |

Classes (index YOLO) : `0 drone, 1 bird, 2 airplane, 3 helicopter`.
Le jeu de **test ne contient que des images réelles** : c'est la note honnête du modèle.

### Résultats obtenus (YOLO11s, 60 epochs, RTX 4070, ~3 h)

Jeu de **test = 1 644 photos réelles** jamais vues pendant l'entraînement :

| Classe | Précision | Rappel | mAP50 |
|---|---|---|---|
| drone | 0,973 | 0,938 | **0,968** |
| oiseau | 0,911 | 0,789 | 0,856 |
| avion | 0,886 | 0,723 | 0,824 |
| hélicoptère | 0,939 | 0,875 | 0,921 |
| **global** | 0,927 | 0,831 | **0,892** |

Question « drone ou pas ? » image par image (seuil 0,45) : **précision 99,9 %, rappel 95,5 %**,
1 seule fausse alarme sur 838 images sans drone. Graphiques (matrice de confusion, courbes PR) :
`runs/skyloc/eval/` et `runs/skyloc/train/`.

⚠️ Ces chiffres sont mesurés sur des photos du web : en conditions réelles (drone lointain de
quelques pixels, téléphone, contre-jour) ils seront plus bas — d'où le zoom guidé par le radar
et l'intérêt d'ajouter vos propres images.

### Conseils pour améliorer le modèle

- **Ajoutez vos propres images** prises avec *votre* téléphone, dans *votre* ciel : c'est ce qui
  améliore le plus les résultats. Annotez-les (ex. [CVAT](https://www.cvat.ai/) ou Label Studio,
  export YOLO), mettez-les dans `data/raw/perso/{images,labels}` et ajoutez une source dans
  `02_build_dataset.py`.
- Ajoutez des **images de ciel vide** (sans label) pour réduire les fausses alarmes.
- Modèle plus gros / plus de résolution : `python scripts/03_train.py --model yolo11m.pt --imgsz 960`.

## Utilisation en temps réel

### 1. Le téléphone comme caméra

- **Android** : appli *IP Webcam* → « Démarrer le serveur » → source `http://<IP_du_tel>:8080/video`
- **Android / iPhone** : *DroidCam* → source `http://<IP_du_tel>:4747/video` (ou mode webcam USB → `0`)
- PC et téléphone sur le **même Wi-Fi**.

Renseignez dans `config.yaml` : la source, et la **géométrie de la caméra** (direction visée
`azimuth_deg` / `elevation_deg` dans le même repère que le radar, champ de vision `hfov_deg` /
`vfov_deg`). Posez le téléphone sur un trépied, à côté du radar, sans le bouger.

### 2. Brancher le radar

Le radar (ou un petit script « passerelle ») envoie chaque piste en **UDP, port 5005**, en JSON :

```json
{"id": 12, "azimuth_deg": 4.2, "elevation_deg": 12.5, "range_m": 350, "speed_mps": 11, "rcs_m2": 0.01}
```

`tools/radar_simulator.py` est un exemple complet d'envoi (sert aussi de modèle pour la passerelle).

### 3. Lancer

```bash
python run_live.py --source http://192.168.1.42:8080/video
```

Test sans radar réel (dans un 2e terminal, une piste fixe au centre de l'image) :
```bash
python tools/radar_simulator.py --fixed 0 10
```

Démo caméra seule sur une vidéo :
```bash
python run_live.py --source ma_video.mp4 --no-radar
```

Touches : `q` quitter · `s` capture · `f` plein écran.
Les alertes sont enregistrées dans `logs/alertes.csv` avec une capture de l'image.

### Lecture de l'écran

| Affichage | Signification |
|---|---|
| Croix + cercle `R#12` | position de la piste radar projetée dans l'image |
| Boîte rouge `drone 0.87` | détection IA (`[zoom]` = trouvée grâce au recadrage radar) |
| Panneau à droite | état de chaque piste : `EN VERIFICATION`, `DRONE CONFIRME`, `PAS UN DRONE (oiseau)`, `HORS CHAMP CAMERA` |
| Bandeau rouge clignotant | **drone confirmé radar + IA** → alerte |
| Bandeau orange | drone vu par la caméra mais pas par le radar |

Réglages de la décision dans `config.yaml` → `fusion` : un drone est confirmé si l'IA voit
« drone » (confiance ≥ `drone_conf`) sur au moins `confirm_hits` des `window` dernières images.

## Structure

```
config.yaml              réglages (caméra, radar, seuils)
run_live.py              application temps réel
skyloc/
  radar.py               réception des pistes radar (UDP/JSON)
  geometry.py            projection azimut/élévation → pixel
  detector.py            YOLO plein champ + zoom sur les zones radar
  fusion.py              association piste ↔ détection + vote temporel
  ui.py                  affichage
  alerts.py              son, captures, journal CSV
scripts/01..04_*.py      pipeline machine learning
tools/radar_simulator.py faux radar pour tester
```
