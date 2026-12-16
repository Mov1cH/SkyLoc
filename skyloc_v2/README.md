# SkyLoc v2 — radar AWR1843BOOST (personnes et drones)

Réécriture complète de `human_tracker.py` / `drone_tracker.py` (retirés du dépôt, toujours dans l'historique git).

## Installation (une fois)

Toutes les dépendances (radar seul + IHM caméra / YOLO) sont dans `requirements.txt`, à la racine du dépôt.

macOS / Linux :

```bash
git clone https://github.com/Mov1cH/SkyLoc.git
cd SkyLoc
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cd skyloc_v2
python -m unittest discover tests # 39 tests, sans la carte
```

Windows (invite de commandes `cmd`) :

```bat
git clone https://github.com/Mov1cH/SkyLoc.git
cd SkyLoc
py -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
cd skyloc_v2
python -m unittest discover tests
```

Sous Windows, la carte radar a besoin du pilote TI XDS110 (installé avec UniFlash ou Code Composer Studio).

À chaque nouveau terminal, réactiver l'environnement avant de lancer `python run.py ...`.

## Utilisation

| Commande | Rôle |
|---|---|
| `python run.py live --profil humain` | radar en direct |
| `python run.py live --profil drone --record --debug` | direct + enregistrement `.npz` + CSV de debug |
| `python run.py live --profil humain --roi-x -1.0 1.3` | couloir : zone = largeur réelle (supprime les échos sur les murs) |
| `python run.py replay enregistrements/session_X.npz` | rejoue un enregistrement (lit aussi les anciens `session_*.pkl` et `debug_*/points.csv`) |
| `python run.py eval enregistrements/session_X.npz --verite verite.csv` | erreurs en cm par distance, fausses pistes, identifiants |
| `python run.py sim --scenario couloir` | même évaluation sur la simulation, sans la carte |
| `python run.py cfg drone` | régénère `configs/drone.cfg` à partir du besoin |
| `python run.py feasibility` | portée de détection et précision attendues par type de cible |
| `python run.py ihm` | **caméra iPhone + YOLO couplée au suivi radar** (voir plus bas) |
| `python run.py ihm --roi-x -1.0 1.3` | idem, dans un couloir |

Clavier dans la fenêtre : **H** aide, **R** réapprendre le décor, **P** points, **E** ellipses, **Espace** pause, **S** capture d'écran, **Échap** quitter.
Au démarrage, restez hors du champ du radar pendant 2 s : il apprend le décor (les meubles peuvent rester).

## Fusion à trois capteurs : radar + caméra + audio (`skyloc/fusion3.py`)

Le radar ne voit un drone qu'à ~3 m et ne le reconnaît que par l'altitude. Une carte STWIN (ou une
autre STM32) écoute le son des hélices et envoie une probabilité de drone par liaison série
(protocole : `firmware/PROTOCOLE_AUDIO.md`). Chaque capteur ajoute une preuve au score de chaque piste :

| Capteur | Preuve |
|---|---|
| Radar | piste au-dessus de `drone_min_alt` (+), piste basse (−) |
| Caméra | cadre YOLO « drone » associé à la piste (+), cadre « humain » (−−) |
| Audio | probabilité de drone, partagée entre les pistes qui ne sont pas des humains |

États : **DRONE**, **PROBABLE**, **ACOUSTIQUE** (entendu, pas encore localisé), **RAS**.

```bash
python -m skyloc.fusion3 --sim                        # démo sans matériel
python -m skyloc.fusion3 --live --audio-port COM5     # radar + carte audio
```

Dans la simulation, le drone vole à hauteur du radar (comme l'essai du 05/11) : le radar seul ne
le reconnaît pas, l'alerte vient de l'audio (« ACOUSTIQUE » dès 10 s) puis de l'audio + caméra (« DRONE »).
Les poids sont des valeurs de départ, à recaler sur des enregistrements réels.
Pas encore fait : le firmware audio de la carte et le branchement dans `ihm_fusion.py`.

## Signature des hélices : carte distance-vitesse (`skyloc/microdoppler.py`)

Le nuage de points ne montre pas les hélices. La carte distance-vitesse complète de la carte
(TLV 5), elle, garde toute l'énergie : le bout des pales va bien plus vite que la vitesse max du
radar, son écho se replie et s'étale sur **tout** l'axe Doppler à la distance du drone. Une
personne ne s'étale que de ±2,5 m/s autour de sa vitesse (bras, jambes).

L'**indice hélices** de chaque piste mesure cet étalement loin de la vitesse de la cible, en
dispersions du bruit. C'est une 4ᵉ preuve dans `fusion3.py` : le radar peut reconnaître un drone
même à hauteur du radar, là où le classement par altitude échoue.

| Profil | Carte | Boucles Doppler | Trame |
|---|---|---|---|
| `drone` | non | 64 | 50 ms |
| `drone_doppler` | oui (128 × 32 cases, 8 Ko) | 32 (−3 dB de signal) | 170 ms (~6/s) |

La trame est allongée automatiquement pour que la carte passe sur la liaison série à 921 600 bauds.

```bash
python run.py cfg drone_doppler                              # génère configs/drone_doppler.cfg
python run.py live --profil drone_doppler --record           # direct + enregistrement avec les cartes
python run.py heatmap enregistrements/session_X.npz --image 0   # indice par piste + image de la carte
python -m skyloc.fusion3 --live --profil drone_doppler       # fusion avec la preuve hélices
```

Sur des cartes simulées (bruit gaussien complexe, amplitude en log2 comme la carte) :

| Cible | Indice moyen | 95 % des trames |
|---|---|---|
| bruit seul | 0,31 | < 0,56 |
| personne 20 dB, 1,2 m/s | 0,35 | < 0,67 |
| personne 30 dB, 2,5 m/s | 0,55 | < 0,98 |
| drone 17 dB | 1,97 | > 1,73 |
| drone 14 dB (SNR mesuré le 05/11) | 1,41 | > 1,15 |
| drone 10 dB | 0,81 | se confond avec une personne |

**Pas encore validé sur la carte.** À faire au premier essai, dans cet ordre :
1. `python run.py live --profil drone_doppler --record`, une personne qui marche devant le radar.
   Si le terminal affiche `[CFG] REFUSE`, ou si aucune trame n'arrive, envoyer la ligne refusée.
2. `python run.py heatmap <fichier> --image 20` : la personne doit apparaître à sa distance, avec
   une vitesse non nulle. Sinon, l'ordre des cases est inversé : mettre
   `HEATMAP_DOPPLER_MAJOR = True` dans `microdoppler.py`.
3. Même enregistrement avec votre drone en vol stationnaire à 2 m, puis 3 m : relever l'indice.
   Recaler `PROP_LO` / `PROP_HI` dans `fusion3.py` entre les valeurs « personne » et « drone ».

## Organisation

```
run.py                   point d'entrée unique
skyloc/profiles.py       TOUS les réglages, un profil par cible (humain, drone)
skyloc/radar_config.py   calcule la configuration radar à partir du besoin (portée, vitesse...)
skyloc/uart.py           ports, envoi de la configuration, décodage des trames
skyloc/pipeline.py       filtrage des points, décor appris, regroupement en amas
skyloc/tracker.py        filtre de Kalman (mesure distance/angle/vitesse) + association
skyloc/evaluate.py       score chiffré contre une vérité terrain
skyloc/sim.py            simulateur calé sur les essais réels du 05/11
skyloc/feasibility.py    portée et précision attendues (calé sur nos mesures)
skyloc/ui.py             interface
skyloc/fusion.py         couplage radar <-> caméra (association cadres YOLO / pistes), sans Qt
skyloc/fusion3.py        fusion radar + hélices + caméra + audio, liaison avec la carte audio
skyloc/microdoppler.py   carte distance-vitesse (TLV 5) : indice hélices par piste
firmware/                détecteur audio embarqué (STWIN, PSoC 62S4) et protocole $AUD
ihm_fusion.py            IHM caméra de ../SkyLock_Humain_Drone + suivi radar v2
tests/                   tests automatiques
```

## Ce qui change par rapport à la v1, et pourquoi

1. **Une seule base de code, deux profils.** Avant, les deux scripts étaient des copies l'un de l'autre et commençaient déjà à diverger.
2. **La configuration radar est calculée, pas écrite à la main.** On donne la portée, la résolution et la vitesse maximale ; le programme vérifie les limites de la carte (fréquence d'échantillonnage, pente, bande, mémoire).
3. **Le filtre travaille en distance / angle / vitesse radiale**, c'est-à-dire ce que le radar mesure vraiment, avec leurs précisions mesurées (distance : quelques cm ; angle : 12 à 18°).
4. **Moins de règles, chacune justifiée par un essai réel :** décor appris, une piste ne naît que d'un amas qui bouge, point isolé loin d'une piste ignoré (écho sur un mur), amas immobile accepté seulement quand la cible se déplace sur le côté, piste figée seulement si elle était lente.
5. **Tout se mesure :** `eval` et `sim` donnent des chiffres (couverture, erreur en cm par distance, fausses pistes, identifiants). Le simulateur reproduit ce qu'on a observé : SNR qui baisse avec la distance, erreur d'angle qui dure plusieurs trames, échos sur les murs, Doppler nul quand on se déplace sur le côté, arrêts progressifs.
6. **Enregistrements en `.npz`** au lieu de pickle : plus sûr, plus compact, lisible avec numpy.

## Résultats (simulation couloir, zone = murs du couloir)

Couverture 98 %, 8 trames de fausses pistes sur 48 s, un seul identifiant pour la personne.

| Distance | Erreur en distance | Erreur sur le côté |
|---|---|---|
| 0-2 m | 5 cm | 26 cm |
| 2-3 m | 8 cm | 35 cm |
| 3-4 m | 8 cm | 46 cm |
| 4-5 m | 10 cm | 46 cm |
| 5-6 m | 11 cm | 28 cm |

Sans limiter la zone aux murs : environ 370 trames de fausses pistes et 2 identifiants, à cause des échos sur les murs.

## Faisabilité (`python run.py feasibility`) — point clé pour le Go/NoGo

Calé sur nos mesures (une personne donne environ 26 dB à 3,5 m), avec un seuil de détection de 12 dB :

| Cible | Portée de détection estimée |
|---|---|
| Personne | ~7,8 m (cohérent avec les essais : points jusqu'à 7 m) |
| Drone moyen (type Mavic, ~0,03 m²) | **~3,3 m** |
| Mini-drone (< 250 g, ~0,01 m²) | **~2,5 m** |

L'erreur sur le côté d'un point est d'environ ±1 m à 5 m (la piste fait environ deux fois mieux).
Les surfaces radar des drones sont des **hypothèses**. À faire : mesurer le SNR de VOTRE drone à 2 m, puis lancer
`python run.py feasibility --snr <SNR mesuré> --at 2 --ser 0.03`.

## Profil drone (recalé sur l'essai du 05/11, 13h55)

- **Portée de détection observée : environ 3 m**, environ 1 point par trame, SNR de 14 à 17 dB. C'est cohérent avec le calcul de faisabilité.
- **Signature des hélices invisible** dans le nuage de points : toutes les vitesses tombent dans une seule case Doppler. Il faudrait la carte distance-vitesse complète de la carte pour classer un drone par ses hélices.
- **Classification par l'altitude seulement** (plus de 1 m au-dessus du radar = « DRONE »). Un drone qui vole à hauteur du radar est affiché « cible ».
- **Configuration à chirps plus longs** : vitesse max 6 m/s au lieu de 11, portée max 10 m. On gagne environ 4 dB de signal, soit environ 30 % de portée en plus.

## Fichier de vérité terrain (pour `eval`)

```
t,id,x,y
0,1,0.3,1.0
10,1,0.3,4.51
20,1,0.3,4.51
30,1,0.3,1.0
```

`t` est en secondes depuis le début de l'enregistrement ; les positions sont interpolées entre deux lignes.
Une cible immobile correspond à deux lignes à la même position.

## Pas encore validé sur la carte

- Les deux fichiers `configs/*.cfg` générés n'ont jamais été envoyés à la carte. Si une ligne est refusée, le terminal affiche `[CFG] REFUSE : ...`.
- Les seuils de classification drone (`drone_min_alt`, `drone_min_spread` dans `profiles.py`) sont à recaler sur un enregistrement de drone.

## Couplage avec la caméra et YOLO (`python run.py ihm`)

L'IHM de `../SkyLock_Humain_Drone` (iPhone via Camo, YOLO humains en vert, drones en rouge) tourne
maintenant avec le suivi radar de la v2. Rien n'est recopié : `ihm_fusion.py` importe
`skylock_ihm.py` tel quel (caméra, YOLO, enregistrement vidéo) et ne remplace que la partie radar.
`skylock_ihm.py` lui-même n'est pas modifié et se lance toujours seul.

Ce que ça change dans l'IHM :
- **Vue de dessus** : pistes confirmées (numéro, traînée, ellipse de précision, flèche de vitesse),
  points retenus colorés par la vitesse, décor appris en rouge sombre, points écartés en gris, zone en pointillés.
- **Vidéo** : chaque piste est projetée (cercle + `#id distance`, flèche au bord si elle est hors champ).
  Un cadre YOLO « humain » associé à une piste affiche `| #id 4.2 m 0.8 m/s`.
- **Association cadre ↔ piste** (`skyloc/fusion.py`, `match_boxes`) : l'angle de la piste doit tomber
  dans le cadre, à la précision latérale de la piste près, et la distance déduite de la hauteur du cadre
  (personne de 1,7 m) doit rester du même ordre que la distance radar. Les cas à deux personnes sont
  tranchés par l'algorithme hongrois.
- **Panneau « Suivi des cibles »** : profil, inversion gauche/droite (coché = `x_sign -1`, comme `live`),
  zone X (couloir), « Réapprendre le décor », et une fiche par cible : distance, angle, vitesse,
  précision, « vue caméra » ou « radar seul ».
- **Bandeau** : `N humain(s) | radar : M`, ou `RADAR : M personne(s) non vue(s) par la caméra`.
- **Mode simulation** : rejoue le simulateur v2 (couloir), sans carte.
- **Enregistrement** : en plus de la vidéo et de `detections.csv`, `radar_pistes.csv` (pistes + `vu_camera`)
  et `radar_v2.npz`, qui se rejoue/s'évalue avec `python run.py replay|eval <dossier>/radar_v2.npz`.

Le `.cfg` proposé par défaut est `configs/<profil>.cfg` ; la période de trame est lue dans le `.cfg`.
Les deux dossiers doivent rester côte à côte (sinon : variable `SKYLOCK_IHM=<chemin du dossier>`).

Limites :
- la caméra est supposée **au même endroit que le radar et orientée pareil**, avec le champ réglé dans
  « FOV horizontal ». Si les cercles des pistes tombent à côté des personnes, régler d'abord ce champ,
  puis l'inversion gauche/droite. Une vraie calibration radar-caméra reste à faire ;
- l'association ne se fait que sur l'angle horizontal et la distance : la hauteur radar est trop imprécise.

