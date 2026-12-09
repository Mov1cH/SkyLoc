# Firmware audio STWIN : détecteur acoustique de drone

La carte écoute avec son micro numérique (IMP34DT05) et envoie 5 fois par seconde une ligne
`$AUD,...` sur l'USB (protocole : `../PROTOCOLE_AUDIO.md`). Le PC la lit avec `skyloc/fusion3.py`.

```
../audio_core/src/      détection, C portable, commune à la STWIN et au PSoC : testée sur PC
../audio_core/test/     tests du coeur sur PC (signaux synthétiques)
stwin/app_audio.c/.h    couche carte STWIN : micro (BSP STWIN, DMA) + USB CDC
```

## Comment le drone est reconnu (étape 1, sans réseau de neurones)

Toutes les 32 ms, FFT de 1024 points à 16 kHz, puis quatre indices :

| Indice | Drone | Ce qu'il rejette |
|---|---|---|
| Énergie 80-2000 Hz au-dessus du **décor appris** (3 s au démarrage, puis minimum glissant) | fort | le bruit habituel du lieu |
| **Harmonicité** sur spectre blanchi : raie à f0 (80-500 Hz) + harmoniques | ~0,9 | le vent (bruit grave sans raie) |
| **Stabilité** de f0 sur 1 s | ~1 | la voix (f0 qui glisse) |
| **Régularité** de l'énergie sur 1 s | ~1 | la voix (syllabes), les claquements |

Une fonction logistique combine les quatre en `p_drone`. Résultats sur signaux synthétiques
(`make test`) :

| Scénario | p_drone | f0 trouvé |
|---|---|---|
| fond seul | 0,00 | |
| drone, f0 = 180 Hz | 0,99 | 180 Hz |
| drone lointain (~14 dB au-dessus du fond) | 0,86 | 180 Hz |
| mini-drone, f0 = 350 Hz | 0,95 | 350 Hz |
| voix | 0,02 | |
| oiseau (chirps 3-6 kHz) | 0,00 | |
| vent (rafales graves) | 0,00 | |

**Ce sont des signaux synthétiques.** Les poids (`W_*` dans `drone_audio.c`) sont à recaler sur des
enregistrements de votre drone. Limite connue : un drone immobile pendant plus d'une minute finit
par être appris comme décor (le décor monte d'environ 0,2 dB/s).

## Tester sur PC (sans carte)

```bash
cd firmware/audio_core/test
make test                              # les 7 scénarios
./test_drone_audio --lines drone       # les lignes $AUD que la carte enverrait
```

## Mettre sur la carte (STM32CubeIDE)

**Pas encore compilé pour la carte** : il manquait la chaîne ARM et le BSP STWIN sur le poste.
La couche carte a seulement été vérifiée en syntaxe, contre des en-têtes factices.

1. Partir d'un projet STWIN qui a déjà le BSP audio et l'USB CDC. Le plus simple : un exemple
   de STSW-STWINKT01 ou de FP-SNS-DATALOG1 qui utilise le micro, ou un projet CubeMX pour
   STM32L4R9ZIJx avec USB_DEVICE en classe CDC et le dossier `Drivers/BSP/STWIN`.
2. Ajouter `../audio_core/src/` et `stwin/` aux sources et aux chemins d'inclusion.
3. Dans `main.c` : `#include "app_audio.h"`, puis `app_audio_init();` dans `USER CODE BEGIN 2`
   et `app_audio_loop();` dans le `while (1)`.
4. Ouvrir `STWIN_audio.h` et vérifier les noms marqués **VERIFIER** en haut de `app_audio.c` :
   instance du micro numérique, nom du périphérique, noms des callbacks DMA. Corriger les `#define`
   si besoin.
5. Activer le FPU (`-mfloat-abi=hard -mfpu=fpv4-sp-d16`, par défaut dans CubeIDE) ; la sortie
   n'utilise pas `printf` flottant.
6. Brancher l'USB de la STWIN, puis côté PC : `python -m skyloc.fusion3 --live --audio-port <port>`
   (le port ST est trouvé seul si on ne le donne pas).

Premier essai conseillé : un terminal série (115200 bauds) pour voir les lignes `$AUD`, puis
siffler une note tenue devant la carte. `f0` doit suivre la note, et `p_drone` monter après ~1 s.
