/* drone_audio.c : voir drone_audio.h. C99, aucune dependance a la carte ni a CMSIS. */
#include "drone_audio.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

#define PI_F      3.14159265358979f
#define DF        ((float)DA_FS / (float)DA_N)      /* 15.6 Hz par case */
#define BAND_LO   80.0f
#define BAND_HI   2000.0f
#define F0_MIN    80.0f
#define F0_MAX    500.0f
#define F0_STEP   2.0f
#define H_MAX     10
#define VOICED_H  0.40f     /* harmonicite minimale pour retenir f0 dans l'historique */
#define STABLE_TOL 0.06f    /* f0 stable : a +/- 6 % de la mediane de la derniere seconde */
#define EPS       1e-12f

/* Poids de la decision (cales sur les signaux de test/test_drone_audio.c, a recaler sur le terrain) */
#define W_BIAS    (-12.0f)
#define W_SNR     0.15f     /* par dB, borne a 30 dB */
#define W_HARM    5.0f
#define W_STAB    3.5f      /* stabilite et regularite sont indispensables : sans elles, */
#define W_STEADY  3.5f      /* un son fort et harmonique (voix) ne suffit pas */
#define WHITEN_HALF 8       /* blanchiment : moyenne locale sur +/- 8 cases (+/- 125 Hz) */

/* --- tampons de calcul (une seule instance d'analyse a la fois) --- */
static float g_win[DA_N];
static float g_cos[DA_N / 2], g_sin[DA_N / 2];
static float g_re[DA_N], g_im[DA_N];
static float g_raw[DA_N / 2 + 1];   /* spectre de puissance */
static float g_pow[DA_N / 2 + 1];   /* spectre blanchi : puissance / moyenne locale */
static int   g_ready;

static void tables_init(void)
{
    if (g_ready) return;
    for (int i = 0; i < DA_N; i++)
        g_win[i] = 0.5f - 0.5f * cosf(2.0f * PI_F * (float)i / (float)(DA_N - 1));
    for (int i = 0; i < DA_N / 2; i++) {
        g_cos[i] = cosf(2.0f * PI_F * (float)i / (float)DA_N);
        g_sin[i] = -sinf(2.0f * PI_F * (float)i / (float)DA_N);
    }
    g_ready = 1;
}

/* FFT complexe radix-2 en place (DA_N puissance de 2). */
static void fft(float *re, float *im)
{
    for (int i = 1, j = 0; i < DA_N; i++) {
        int bit = DA_N >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) {
            float t = re[i]; re[i] = re[j]; re[j] = t;
            t = im[i]; im[i] = im[j]; im[j] = t;
        }
    }
    for (int len = 2; len <= DA_N; len <<= 1) {
        int step = DA_N / len;
        for (int i = 0; i < DA_N; i += len) {
            for (int k = 0; k < len / 2; k++) {
                float wr = g_cos[k * step], wi = g_sin[k * step];
                int a = i + k, b = a + len / 2;
                float xr = re[b] * wr - im[b] * wi;
                float xi = re[b] * wi + im[b] * wr;
                re[b] = re[a] - xr; im[b] = im[a] - xi;
                re[a] += xr;        im[a] += xi;
            }
        }
    }
}

static float clampf(float x, float lo, float hi) { return x < lo ? lo : (x > hi ? hi : x); }

/* Energie du lobe principal (case la plus proche +/- 1) autour d'une frequence. */
static float lobe(float f)
{
    int k = (int)(f / DF + 0.5f);
    if (k < 1 || k >= DA_N / 2) return 0.0f;
    return g_pow[k - 1] + g_pow[k] + g_pow[k + 1];
}

/* Pic (max des deux cases voisines) a une frequence. */
static float peak(float f)
{
    int k = (int)(f / DF);
    if (k < 0 || k + 1 > DA_N / 2) return 0.0f;
    return g_pow[k] > g_pow[k + 1] ? g_pow[k] : g_pow[k + 1];
}

static int n_harm(float f0)
{
    int h = (int)(BAND_HI / f0);
    return h > H_MAX ? H_MAX : h;
}

/* f0 par somme harmonique, avec penalite des demi-harmoniques (evite de choisir f0/2). */
static float find_f0(void)
{
    float best = 0.0f, best_f = 0.0f;
    for (float f = F0_MIN; f <= F0_MAX; f += F0_STEP) {
        int H = n_harm(f);
        float s = 0.0f;
        for (int h = 1; h <= H; h++)
            s += peak(f * (float)h) - 0.5f * peak(f * ((float)h - 0.5f));
        s /= (float)H;
        if (s > best) { best = s; best_f = f; }
    }
    return best_f;
}

static float median(const float *v, int n)
{
    float t[DA_HIST];
    memcpy(t, v, (size_t)n * sizeof(float));
    for (int i = 1; i < n; i++) {           /* tri par insertion : n <= 32 */
        float x = t[i];
        int j = i - 1;
        while (j >= 0 && t[j] > x) { t[j + 1] = t[j]; j--; }
        t[j + 1] = x;
    }
    return n % 2 ? t[n / 2] : 0.5f * (t[n / 2 - 1] + t[n / 2]);
}

static void analyse(da_state_t *s)
{
    da_features_t *o = &s->last;
    double sq = 0.0;
    for (int i = 0; i < DA_N; i++) {
        float x = (float)s->in[i] / 32768.0f;
        sq += (double)x * x;
        g_re[i] = x * g_win[i];
        g_im[i] = 0.0f;
    }
    o->level_db = 10.0f * log10f((float)(sq / DA_N) + EPS);
    fft(g_re, g_im);
    for (int k = 0; k <= DA_N / 2; k++)
        g_raw[k] = g_re[k] * g_re[k] + g_im[k] * g_im[k];

    int klo = (int)(BAND_LO / DF + 0.5f), khi = (int)(BAND_HI / DF + 0.5f);
    float e = EPS;
    for (int k = klo; k <= khi; k++) e += g_raw[k];

    /* blanchiment : un bruit colore (vent dans les graves) devient plat, une raie reste une raie */
    float run = 0.0f;
    int a0 = 0, a1 = -1;
    for (int k = 0; k <= DA_N / 2; k++) {
        int lo = k - WHITEN_HALF < 0 ? 0 : k - WHITEN_HALF;
        int hi = k + WHITEN_HALF > DA_N / 2 ? DA_N / 2 : k + WHITEN_HALF;
        while (a1 < hi) run += g_raw[++a1];
        while (a0 < lo) run -= g_raw[a0++];
        float m = run / (float)(hi - lo + 1);
        g_pow[k] = g_raw[k] / (m + EPS);
    }
    float ew = EPS;
    for (int k = klo; k <= khi; k++) ew += g_pow[k];

    /* decor appris : moyenne au demarrage, puis minimum glissant (descend vite, monte ~0,2 dB/s) */
    float t_s = (float)s->total / (float)DA_FS;
    if (t_s < (float)DA_LEARN_S) {
        s->learn_sum += e;
        s->learn_n++;
        s->floor = s->learn_sum / (float)s->learn_n;
    } else if (e < s->floor) {
        s->floor += 0.2f * (e - s->floor);
    } else {
        s->floor *= 1.0015f;
        if (s->floor > e) s->floor = e;
    }
    o->snr_db = clampf(10.0f * log10f(e / (s->floor + EPS)), 0.0f, 40.0f);

    /* harmonicite */
    float f0 = find_f0();
    float he = 0.0f;
    if (f0 > 0.0f) {
        int H = n_harm(f0);
        for (int h = 1; h <= H; h++) he += lobe(f0 * (float)h);
    }
    o->harmonicity = clampf(he / ew, 0.0f, 1.0f);
    o->f0_hz = o->harmonicity >= VOICED_H ? f0 : 0.0f;

    /* historique d'une seconde */
    s->f0_hist[s->hist_i] = o->f0_hz;
    s->e_hist[s->hist_i] = 10.0f * log10f(e);
    s->hist_i = (s->hist_i + 1) % DA_HIST;

    float voiced[DA_HIST];
    int nv = 0;
    for (int i = 0; i < DA_HIST; i++)
        if (s->f0_hist[i] > 0.0f) voiced[nv++] = s->f0_hist[i];
    int stable = 0;
    if (nv > 0) {
        float m = median(voiced, nv);
        for (int i = 0; i < nv; i++)
            if (fabsf(voiced[i] - m) <= STABLE_TOL * m) stable++;
    }
    o->stability = (float)stable / (float)DA_HIST;

    float mean = 0.0f, var = 0.0f;
    for (int i = 0; i < DA_HIST; i++) mean += s->e_hist[i];
    mean /= (float)DA_HIST;
    for (int i = 0; i < DA_HIST; i++) var += (s->e_hist[i] - mean) * (s->e_hist[i] - mean);
    o->steadiness = clampf(1.0f - sqrtf(var / (float)DA_HIST) / 6.0f, 0.0f, 1.0f);

    float z = W_BIAS + W_SNR * clampf(o->snr_db, 0.0f, 30.0f) + W_HARM * o->harmonicity
            + W_STAB * o->stability + W_STEADY * o->steadiness;
    o->p_drone = t_s < (float)DA_LEARN_S ? 0.0f : 1.0f / (1.0f + expf(-z));
}

void da_init(da_state_t *s)
{
    tables_init();
    memset(s, 0, sizeof(*s));
    for (int i = 0; i < DA_HIST; i++) s->e_hist[i] = -120.0f;
}

const da_features_t *da_last(const da_state_t *s) { return &s->last; }

size_t da_format_line(char *buf, size_t cap, uint32_t seq, float p, float level_db, float f0)
{
    int pct = (int)(clampf(p, 0.0f, 1.0f) * 100.0f + 0.5f);
    int lv = (int)(level_db * 10.0f + (level_db < 0 ? -0.5f : 0.5f));   /* dixiemes de dB */
    int alv = lv < 0 ? -lv : lv;
    int n = snprintf(buf, cap, "$AUD,%lu,%d,%s%d.%d,%d\r\n", (unsigned long)seq, pct,
                     lv < 0 ? "-" : "", alv / 10, alv % 10, (int)(f0 + 0.5f));
    return (n < 0 || (size_t)n >= cap) ? 0 : (size_t)n;
}

void da_push(da_state_t *s, const int16_t *pcm, size_t n, da_emit_fn emit, void *user)
{
    const uint32_t report = (uint32_t)DA_FS * DA_REPORT_MS / 1000u;
    for (size_t i = 0; i < n; i++) {
        s->in[s->fill++] = pcm[i];
        s->total++;
        s->since_report++;
        if (s->fill == DA_N) {
            analyse(s);
            memmove(s->in, s->in + DA_HOP, (DA_N - DA_HOP) * sizeof(int16_t));
            s->fill = DA_N - DA_HOP;
        }
        if (s->since_report >= report) {
            s->since_report -= report;
            if (emit) {
                char line[48];
                size_t len = da_format_line(line, sizeof line, s->seq, s->last.p_drone,
                                            s->last.level_db, s->last.f0_hz);
                if (len) emit(line, len, user);
            }
            s->seq++;
        }
    }
}
