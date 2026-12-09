/*
 * Tests du coeur drone_audio sur PC (aucune carte) : signaux synthetiques.
 *   make test                     tous les scenarios, avec verdict
 *   ./test_drone_audio --lines drone    lignes $AUD brutes (pour tester la chaine Python)
 */
#include "../core/drone_audio.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define FS      DA_FS
#define PI      3.14159265358979
#define T_BG    4.0     /* s de fond seul (apprentissage du decor) */
#define T_SIG   8.0     /* s de signal */

static uint32_t rng = 12345u;
static double noise(void)                  /* uniforme -1..1, deterministe */
{
    rng = rng * 1664525u + 1013904223u;
    return (double)(rng >> 8) / 8388608.0 - 1.0;
}

typedef double (*gen_fn)(double t, double *state);

static double bg(double t, double *st) { (void)t; (void)st; return 0.003 * noise(); }   /* ~ -55 dBFS */

/* hélices : f0 avec une légère derive lente, harmoniques decroissantes, modulation de 2 % */
static double drone_at(double t, double *st, double f0, double amp)
{
    double f = f0 * (1.0 + 0.01 * sin(2 * PI * 0.3 * t));
    st[0] += 2 * PI * f / FS;
    double s = 0.0;
    for (int h = 1; h <= 10; h++) s += sin(h * st[0] + h * 0.7) / pow(h, 0.7);
    return amp * s * (1.0 + 0.02 * sin(2 * PI * 7 * t)) / 4.0 + 0.01 * noise() * amp;
}
static double drone(double t, double *st)      { return drone_at(t, st, 180.0, 0.20); }
static double drone_far(double t, double *st)  { return drone_at(t, st, 180.0, 0.02); }
static double mini_drone(double t, double *st) { return drone_at(t, st, 350.0, 0.10); }

/* voix : f0 qui glisse 110-220 Hz, syllabes a 4 Hz (60 % du temps), formants grossiers */
static double voice(double t, double *st)
{
    double f = 165.0 + 55.0 * sin(2 * PI * 0.9 * t) + 20.0 * sin(2 * PI * 3.1 * t);
    st[0] += 2 * PI * f / FS;
    double syl = fmod(t * 4.0, 1.0) < 0.6 ? sin(PI * fmod(t * 4.0, 1.0) / 0.6) : 0.0;
    double s = 0.0;
    for (int h = 1; h <= 12; h++) {
        double fh = h * f, form = exp(-pow((fh - 700) / 400, 2)) + 0.6 * exp(-pow((fh - 1200) / 300, 2));
        s += (0.2 + form) * sin(h * st[0]);
    }
    return 0.15 * syl * s / 3.0;
}

/* oiseau : chirps 3-6 kHz de 80 ms, 3 par seconde */
static double bird(double t, double *st)
{
    double ph = fmod(t * 3.0, 1.0);
    if (ph > 0.24) return 0.0;
    double f = 3000.0 + 3000.0 * ph / 0.24;
    st[0] += 2 * PI * f / FS;
    return 0.2 * sin(st[0]) * sin(PI * ph / 0.24);
}

/* vent : bruit filtre passe-bas (rafales), large bande dans les graves */
static double wind(double t, double *st)
{
    double gust = 0.6 + 0.4 * sin(2 * PI * 0.4 * t);
    st[0] = 0.995 * st[0] + 0.05 * noise();
    st[1] = 0.9 * st[1] + 0.1 * st[0];
    return 0.5 * gust * st[1];
}

typedef struct {
    const char *name;
    gen_fn gen;
    double p_min, p_max;       /* p moyen attendu sur les 4 dernieres secondes */
    double f0_expect;          /* 0 : pas de verification */
} scenario_t;

static const scenario_t SC[] = {
    {"fond",       NULL,       0.00, 0.10, 0},
    {"drone",      drone,      0.80, 1.00, 180},
    {"drone_loin", drone_far,  0.50, 1.00, 180},
    {"mini_drone", mini_drone, 0.80, 1.00, 350},
    {"voix",       voice,      0.00, 0.40, 0},
    {"oiseau",     bird,       0.00, 0.10, 0},
    {"vent",       wind,       0.00, 0.20, 0},
};
#define NSC (int)(sizeof SC / sizeof SC[0])

typedef struct { int print; } emit_ctx;
static void emit(const char *line, size_t len, void *user)
{
    if (((emit_ctx *)user)->print) fwrite(line, 1, len, stdout);
}

/* Fait tourner un scenario ; renvoie le p moyen et le f0 median sur la fin. */
static void run(const scenario_t *sc, int print, double *p_mean, double *f0_med, da_features_t *last)
{
    static da_state_t s;
    da_init(&s);
    rng = 12345u;
    double st[2] = {0, 0}, psum = 0;
    int pn = 0;
    float f0s[512];
    int nf = 0;
    emit_ctx ctx = {print};
    int16_t blk[256];                       /* blocs de 16 ms, comme un demi-tampon DMA */
    long total = (long)((T_BG + T_SIG) * FS);
    for (long i = 0; i < total; i += 256) {
        for (int j = 0; j < 256; j++) {
            double t = (double)(i + j) / FS;
            double x = bg(t, NULL);
            if (sc->gen && t >= T_BG) x += sc->gen(t - T_BG, st);
            if (x > 1) x = 1;
            if (x < -1) x = -1;
            blk[j] = (int16_t)(x * 32767.0);
        }
        da_push(&s, blk, 256, emit, &ctx);
        double t = (double)(i + 256) / FS;
        if (t >= T_BG + T_SIG - 4.0) {
            psum += da_last(&s)->p_drone;
            pn++;
            if (da_last(&s)->f0_hz > 0 && nf < 512) f0s[nf++] = da_last(&s)->f0_hz;
        }
    }
    *p_mean = pn ? psum / pn : 0;
    /* mediane simple */
    for (int a = 1; a < nf; a++)
        for (int b = a; b > 0 && f0s[b - 1] > f0s[b]; b--) { float tmp = f0s[b]; f0s[b] = f0s[b - 1]; f0s[b - 1] = tmp; }
    *f0_med = nf ? f0s[nf / 2] : 0;
    *last = *da_last(&s);
}

static int test_format(void)
{
    char b[48];
    struct { uint32_t seq; float p, lv, f0; const char *want; } c[] = {
        {7, 0.87f, -31.5f, 182.f, "$AUD,7,87,-31.5,182\r\n"},
        {0, 0.0f, -0.4f, 0.f, "$AUD,0,0,-0.4,0\r\n"},
        {12, 1.0f, 3.2f, 349.6f, "$AUD,12,100,3.2,350\r\n"},
        {3, 1.7f, -120.0f, 0.f, "$AUD,3,100,-120.0,0\r\n"},
    };
    int bad = 0;
    for (size_t i = 0; i < sizeof c / sizeof c[0]; i++) {
        da_format_line(b, sizeof b, c[i].seq, c[i].p, c[i].lv, c[i].f0);
        if (strcmp(b, c[i].want)) { printf("FORMAT KO : %s attendu %s", b, c[i].want); bad++; }
    }
    printf("format des lignes : %s\n", bad ? "KO" : "OK");
    return bad;
}

int main(int argc, char **argv)
{
    if (argc == 3 && !strcmp(argv[1], "--lines")) {
        for (int i = 0; i < NSC; i++)
            if (!strcmp(SC[i].name, argv[2])) {
                double p, f;
                da_features_t l;
                run(&SC[i], 1, &p, &f, &l);
                return 0;
            }
        fprintf(stderr, "scenario inconnu\n");
        return 2;
    }
    int bad = test_format();
    printf("\n%-11s %6s %6s | %6s %5s %5s %6s | %s\n", "scenario", "p", "f0", "snr", "harm", "stab", "regul", "verdict");
    for (int i = 0; i < NSC; i++) {
        double p, f0;
        da_features_t l;
        run(&SC[i], 0, &p, &f0, &l);
        int ok = p >= SC[i].p_min && p <= SC[i].p_max;
        if (ok && SC[i].f0_expect > 0) ok = fabs(f0 - SC[i].f0_expect) <= 0.06 * SC[i].f0_expect;
        bad += !ok;
        printf("%-11s %6.2f %6.0f | %6.1f %5.2f %5.2f %6.2f | %s (attendu p %.2f-%.2f%s)\n", SC[i].name, p, f0,
               l.snr_db, l.harmonicity, l.stability, l.steadiness, ok ? "OK" : "KO", SC[i].p_min, SC[i].p_max,
               SC[i].f0_expect > 0 ? ", f0 verifie" : "");
    }
    printf("\n%s\n", bad ? "ECHEC" : "TOUS LES TESTS PASSENT");
    return bad ? 1 : 0;
}
