# Firmware audio PSoC 62S4 Pioneer Kit (CY8CKIT-062S4)

Même détecteur que la STWIN (`../audio_core`), même protocole (`$AUD`, voir `../PROTOCOLE_AUDIO.md`),
envoyé par l'UART du KitProg3, c'est-à-dire par le même câble USB que la programmation.
Le PC le trouve seul (`AudioLink` reconnaît le KitProg3, VID 0x04B4).

## Le kit n'a pas de micro : en brancher un

| Mode | Matériel | Réglage |
|---|---|---|
| **Analogique** (par défaut) | module micro à électret avec ampli, sortie centrée sur VDD/2 (ex. MAX9814, ~5 €) : OUT sur **A0**, VDD sur 3,3 V, GND | `APP_MIC_ANALOG 1` |
| PDM | micro MEMS numérique PDM : CLK sur D4, DATA sur D5 | `APP_MIC_ANALOG 0` |

Le mode analogique passe par l'ADC SAR, présent à coup sûr. Le mode PDM dépend du bloc
PDM-PCM, présent sur d'autres PSoC 6 mais **non confirmé pour la CY8C6244** : si la compilation
ou `cyhal_pdm_pcm_init` échoue, rester en analogique. Le MAX9814 a un gain automatique, ce qui
aide pour les drones lointains.

## Créer le projet (ModusToolbox)

**Pas encore compilé pour la carte** : écrit sans ModusToolbox, vérifié en syntaxe seulement
(les deux modes micro), contre des en-têtes factices.

1. Project Creator : carte **CY8CKIT-062S4**, application **Hello World** (elle contient déjà
   `mtb-hal-cat1` et `retarget-io`).
2. Remplacer son `main.c` par celui de ce dossier.
3. Copier `../audio_core/src/drone_audio.c` et `drone_audio.h` dans le projet (à côté de
   `main.c` suffit : le Makefile de ModusToolbox compile tout ce qui est dans le dossier).
4. Pour changer de micro ou de broche, dans le `Makefile` du projet :
   `DEFINES+=APP_MIC_ANALOG=0` ou `DEFINES+=APP_MIC_PIN=CYBSP_A1`.
5. `make build` puis `make program` (ou les boutons de l'IDE).
6. Contrôler les points marqués **VERIFIER** dans `main.c` (broches, PLL pour le PDM).

## Premiers essais

1. Terminal série à 115200 bauds sur le port KitProg3 : une ligne `# SkyLoc audio ...`, puis
   5 lignes `$AUD` par seconde. Pendant les 3 premières secondes, `p_drone` reste à 0 : la carte
   apprend le fond sonore (ne pas faire de bruit).
2. Siffler une note tenue : `f0` suit la note, `p_drone` monte au bout d'environ 1 s, la LED s'allume.
3. Si le niveau (3ᵉ champ) reste vers -90 dB : micro mal branché ou `APP_ADC_GAIN` trop faible.
   S'il colle vers 0 dB : saturation, baisser `APP_ADC_GAIN` (ou le gain du module).
4. Côté PC : `python -m skyloc.fusion3 --live --audio-port <port KitProg3>`.

## Différences avec la STWIN

| | STWIN | PSoC 62S4 |
|---|---|---|
| Micro | intégré (IMP34DT05) | à brancher |
| Liaison PC | USB CDC natif | UART du KitProg3 |
| Coeur | Cortex-M4 120 MHz | Cortex-M4 150 MHz (+ M0+) |
| Mémoire | 640 Ko de RAM | 128 Ko de RAM (le détecteur en utilise ~25 Ko) |

Le coeur de détection est identique : un réglage fait sur l'un vaut pour l'autre.
