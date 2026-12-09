# SkyLock — IHM radar + iPhone : humains en vert, drones en rouge

Il s'agit de l'IHM du 22 septembre (radar AWR1843BOOST + iPhone via Camo), à laquelle on a ajouté
deux détecteurs YOLO qui tournent ensemble sur chaque image :

| Cadre | Objet | Modèle |
|---|---|---|
| **Vert** | humain | `yolo11n.pt`, le modèle standard (fourni dans `modeles`) |
| **Rouge** | drone | `best.pt`, entraîné sur le dataset de 100 images `DroneDatasetTrainSnippet_4743` |

Un bandeau en bas de la vidéo affiche « DRONE DÉTECTÉ » en rouge, ou « N humain(s) » en vert.
Si des points radar tombent dans un cadre, sa distance et sa vitesse s'ajoutent à l'étiquette.

## 1. Installation (une seule fois)
Dans ce dossier (barre d'adresse de l'Explorateur, taper `cmd`, Entrée) :

    py -m pip install -r requirements.txt

## 2. Lancement
Garder `skylock_ihm.py` et `best.pt` dans le même dossier. Le `.cfg` radar (par ex. `awr1843_drone.cfg`)
peut aussi y être, ou se choisir avec le bouton « … ».

    py skylock_ihm.py

1. Radar : choisir les ports, puis « Démarrer le radar ». Sans carte : cocher « Mode simulation ».
2. Caméra : ouvrir Camo avec l'iPhone, « Détecter les caméras », puis « Démarrer la caméra ».
3. Détection IA : laisser « Humains » et « Drones » cochés, puis « Activer la détection ».

Chaque détecteur a son propre seuil de confiance :
- **Humains, 0,50** : monter le seuil s'il voit des humains là où il n'y en a pas.
- **Drones, 0,35** : le baisser pour attraper des drones plus petits, au prix de plus de fausses alarmes.

Sur un PC sans carte graphique NVIDIA, compter environ 6 à 8 analyses par seconde avec les deux
modèles. Décocher l'un des deux double la vitesse.

## 3. Modèles humains et téléchargement
`yolo11n.pt` est déjà fourni dans le dossier `modeles`. `yolo11s.pt` et `yolo11m.pt` se téléchargent
au premier usage, dans le premier dossier où l'IHM a le droit d'écrire :
`modeles` à côté du script, puis `%LOCALAPPDATA%\SkyLock\modeles`, puis `skylock_modeles` dans ton
dossier utilisateur.

Si le téléchargement échoue (par exemple « Curl return value 23 » = écriture impossible), le journal
donne le lien. Ouvre-le dans ton navigateur et mets le fichier `.pt` dans le dossier `modeles`.
Causes fréquentes :
- l'IHM est lancée depuis l'intérieur du zip au lieu d'un dossier décompressé ;
- le dossier est protégé par Windows Defender (« Accès contrôlé aux dossiers ») ou par OneDrive ;
- il n'y a plus de place sur le disque (`yolo11m.pt` pèse 40 Mo).

Sur un PC sans carte NVIDIA, `yolo11m.pt` est environ 4 fois plus lent que `yolo11n.pt`. Le `n`
suffit pour des personnes à quelques dizaines de mètres.

### Aucun cadre n'apparaît ?
Regarde le texte en bas à gauche de la vidéo :
- **rien** : la détection n'est pas activée (« Activer la détection ») ;
- **« IA : chargement des modeles... »** qui ne disparaît pas : un modèle n'a pas pu être chargé,
  la raison est dans le Journal ;
- **« IA active : N ms / image »** : l'IA tourne. S'il n'y a toujours aucun cadre, elle ne voit
  rien au-dessus du seuil : baisse « Confiance min ».

## 4. Humains et drones toujours distingués
Les deux modèles gardent toutes leurs détections, même quand les cadres se chevauchent : un humain
reste en vert, un drone reste en rouge, quoi qu'il arrive. Le bandeau compte les deux
(« DRONE DETECTE (1) | 2 humain(s) »). Revers : si le modèle standard prend un drone pour une
personne, on voit un cadre rouge et un cadre vert au même endroit ; monter le seuil « Humains »
si ça arrive souvent.

## 5. Ce qu'il faut savoir sur le modèle drone
- Il a été vérifié sur les 100 images : 97 % des drones sont trouvés. Le chiffre est optimiste,
  car 80 de ces images ont servi à l'entraîner.
- Aucune image ne vient de ton iPhone, et aucune ne contient d'oiseau. Sur le terrain, attends-toi
  à des drones ratés de loin, et peut-être à des oiseaux encadrés en rouge.
- Pour l'améliorer, le plus efficace est de filmer ton propre drone avec l'IHM (« ● Enregistrer »),
  puis d'annoter ces images et de réentraîner (voir ci-dessous).

## 6. Réentraîner le modèle drone sur le dataset
Les dossiers sont ceux de `DroneDatasetTrainSnippet_4743` (images + annotations .xml) :

    py preparer_dataset.py Drone_TrainSet_100Snippet Drone_TrainSet_XMLs_100Snippet --sortie dataset_yolo
    py entrainer_drone.py --data dataset_yolo/data.yaml

Pour ajouter d'autres images annotées (tes vidéos, des images de ciel vide…) :

    py preparer_dataset.py mes_images mes_xml --sortie dataset_yolo --ajouter

Le nouveau `best.pt` est copié à côté du script, et l'IHM l'utilise au prochain lancement.

## 7. Version couplée au suivi radar SkyLoc v2
Le même écran, avec le suivi des personnes de `skyloc_v2` (pistes numérotées, décor appris, filtre de
Kalman) et l'association cadre YOLO ↔ piste radar, se lance depuis le dossier `skyloc_v2` :

    python run.py ihm

Ce fichier `skylock_ihm.py` n'est pas modifié : la version couplée l'importe. Détails dans `skyloc_v2/README.md`.
