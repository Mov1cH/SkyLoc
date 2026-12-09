/*
 * drone_audio : detecteur acoustique de drone, C portable (aucune dependance a la carte).
 *
 * Entree : PCM 16 bits mono a DA_FS Hz, par blocs de taille quelconque.
 * Sortie : une ligne "$AUD,<seq>,<p_drone 0..100>,<niveau_dB>,<f0_Hz>\r\n" toutes les
 *          DA_REPORT_MS millisecondes (protocole : ../../PROTOCOLE_AUDIO.md).
 *
 * Principe (etape 1, avant le reseau de neurones) : un drone produit un son
 *   - HARMONIQUE : raie a la frequence de passage des pales f0 (80-500 Hz) + harmoniques ;
 *   - STABLE     : f0 bouge peu d'une trame a l'autre (contrairement a la voix) ;
 *   - CONTINU    : energie reguliere (la voix est hachee en syllabes) ;
 *   - AU-DESSUS DU DECOR : le bruit de fond du lieu est appris en continu (minimum glissant).
 * Ces quatre indices sont combines en une probabilite par une fonction logistique.
 */
#ifndef DRONE_AUDIO_H
#define DRONE_AUDIO_H

#include <stdint.h>
#include <stddef.h>

#define DA_FS           16000   /* Hz */
#define DA_N            1024    /* points de FFT (64 ms) */
#define DA_HOP          512     /* une analyse toutes les 32 ms */
#define DA_REPORT_MS    200     /* une ligne $AUD toutes les 200 ms (5 Hz) */
#define DA_HIST         32      /* ~1 s d'historique (32 x 32 ms) */
#define DA_LEARN_S      3       /* apprentissage du decor au demarrage : p = 0 */

typedef struct {
    float snr_db;        /* energie de la bande 80-2000 Hz au-dessus du decor appris */
    float harmonicity;   /* part de l'energie de la bande sur f0 et ses harmoniques, 0..1 */
    float stability;     /* part des trames de la derniere seconde ou f0 reste stable, 0..1 */
    float steadiness;    /* regularite de l'energie sur la derniere seconde, 0..1 */
    float f0_hz;         /* frequence fondamentale estimee (0 si non harmonique) */
    float level_db;      /* niveau sonore en dBFS */
    float p_drone;       /* probabilite finale, 0..1 */
} da_features_t;

typedef struct {
    int16_t  in[DA_N];            /* fenetre glissante d'echantillons */
    uint32_t fill;                /* echantillons recus depuis la derniere analyse */
    uint32_t total;               /* echantillons recus depuis le debut */
    uint32_t since_report;        /* echantillons depuis la derniere ligne */
    uint32_t seq;
    float    floor;               /* decor appris (energie de bande) */
    float    learn_sum;
    uint32_t learn_n;
    float    f0_hist[DA_HIST];    /* 0 = trame non harmonique */
    float    e_hist[DA_HIST];
    uint32_t hist_i;
    da_features_t last;
} da_state_t;

/* Reinitialise tout, y compris le decor appris. */
void da_init(da_state_t *s);

/* Ajoute n echantillons. Appelle emit(ligne, longueur, user) a chaque ligne $AUD prete. */
typedef void (*da_emit_fn)(const char *line, size_t len, void *user);
void da_push(da_state_t *s, const int16_t *pcm, size_t n, da_emit_fn emit, void *user);

/* Derniers indices calcules (debug). */
const da_features_t *da_last(const da_state_t *s);

/* Formate une ligne $AUD dans buf (sans printf flottant : compatible newlib-nano). */
size_t da_format_line(char *buf, size_t cap, uint32_t seq, float p, float level_db, float f0);

#endif
