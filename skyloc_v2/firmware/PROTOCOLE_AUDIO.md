# Protocole audio : carte STWIN (ou STM32) -> PC

La carte analyse le son et envoie **une ligne ASCII environ 5 fois par seconde** sur son port série USB
(CDC virtuel, 115200 bauds). Le PC la lit avec `skyloc/fusion3.py` (`AudioLink`).

```
$AUD,<seq>,<p_drone>,<niveau_dB>,<f0_Hz>\r\n
```

| Champ | Type | Rôle |
|---|---|---|
| `seq` | entier | compteur incrémenté à chaque ligne (le PC compte les pertes) |
| `p_drone` | 0 à 100 | confiance du modèle embarqué qu'un drone est audible (%) |
| `niveau_dB` | réel | niveau sonore (relatif, pour le debug et le seuil de silence) |
| `f0_Hz` | réel >= 0 | fréquence de passage des pales estimée, 0 si inconnue |

Exemple : `$AUD,128,87,-31.5,182`

Une ligne mal formée est ignorée. Sans ligne valide pendant 2 s, le PC considère l'audio perdu
et la fusion continue avec le radar et la caméra seuls.

## Côté carte

Étape 1, faite : détection par harmonicité, stabilité et décor appris, sans réseau de neurones.
Le coeur commun est dans `audio_core/`, avec une couche par carte :
- `stwin_audio/` : STWIN, micro intégré, USB CDC ;
- `psoc62s4_audio/` : PSoC 62S4 Pioneer Kit, micro à brancher, UART du KitProg3.

Étape 2, à faire : remplacer le calcul de `p_drone` par un petit CNN int8 (STM32Cube.AI / ST Edge AI)
sur mel-spectrogramme, entraîné sur vos enregistrements (classes drone / voix / oiseau / vent / ambiant).
Le protocole ne change pas.

## Tester la chaîne PC sans carte

```bash
python -m skyloc.fusion3 --sim
```
