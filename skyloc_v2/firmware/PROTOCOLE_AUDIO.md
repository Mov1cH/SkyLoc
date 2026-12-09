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

## Côté carte (à écrire)

1. Micro numérique IMP34DT05 (STWIN) en PDM, puis DMA vers PCM 16 kHz.
2. Fenêtres de 1 s, recouvrement 50 % : mel-spectrogramme (CMSIS-DSP).
3. Petit CNN int8 (STM32Cube.AI / ST Edge AI) : classes drone / voix / oiseau / vent / ambiant.
4. `p_drone` = sortie softmax de la classe drone, puis `printf` de la ligne ci-dessus.

Avant d'avoir le modèle, un premier firmware peut envoyer `p_drone` calculé à partir de l'énergie
dans la bande 100 Hz à 2 kHz : la chaîne PC (`python -m skyloc.fusion3 --live`) se teste déjà avec.

## Tester la chaîne PC sans carte

```bash
python -m skyloc.fusion3 --sim
```
