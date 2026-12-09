/*
 * PSoC 62S4 Pioneer Kit (CY8CKIT-062S4) : detecteur acoustique de drone.
 *
 *   micro --> 16 kHz --> drone_audio (meme coeur que la STWIN) --> UART KitProg3 (USB) --> $AUD
 *
 * Le kit n'a PAS de micro : en brancher un.
 *   APP_MIC_ANALOG = 1 (defaut) : module micro analogique a electret avec ampli
 *       (ex. MAX9814, sortie centree sur VDD/2) sur l'entree Arduino A0. L'ADC SAR existe a coup sur.
 *   APP_MIC_ANALOG = 0 : micro numerique PDM sur le bloc PDM-PCM, SI la puce CY8C6244 l'a
 *       (non confirme : si la compilation ou cyhal_pdm_pcm_init echoue, rester en analogique).
 *
 * Projet ModusToolbox : partir de l'exemple « Hello World » pour CY8CKIT-062S4 (il contient deja
 * mtb-hal-cat1 et retarget-io), remplacer son main.c par celui-ci et ajouter ../audio_core/src.
 * Voir README.md.
 *
 * ATTENTION : ecrit sans ModusToolbox sous la main, verifie en syntaxe seulement contre des
 * en-tetes factices. Les points marques VERIFIER sont a controler a la premiere compilation.
 */
#include <stdio.h>
#include <string.h>

#include "cyhal.h"
#include "cybsp.h"
#include "cy_retarget_io.h"
#include "drone_audio.h"

/* ---------------------------------------------------------------- reglages */
#ifndef APP_MIC_ANALOG
#define APP_MIC_ANALOG   1
#endif
#ifndef APP_MIC_PIN
#define APP_MIC_PIN      CYBSP_A0       /* VERIFIER : broche Arduino A0 du kit */
#endif
#ifndef APP_ADC_GAIN
#define APP_ADC_GAIN     16             /* ramene les comptes ADC (~12 bits) vers la plage 16 bits */
#endif
#ifndef APP_PDM_CLK
#define APP_PDM_CLK      CYBSP_D4       /* VERIFIER : broches PDM possibles dans la datasheet */
#define APP_PDM_DATA     CYBSP_D5
#endif
#define APP_BAUD         115200U

#define BLOCK            256U           /* 16 ms a 16 kHz */

/* deux tampons alternes : le materiel remplit l'un pendant que la boucle traite l'autre */
#if APP_MIC_ANALOG
static int32_t s_buf[2][BLOCK];
#else
static int16_t s_buf[2][BLOCK];
#endif
static volatile int s_filling;          /* tampon en cours de remplissage */
static volatile int s_ready = -1;       /* tampon pret a traiter, -1 : aucun */
static volatile uint32_t s_overruns;

static da_state_t s_da;

static void fail(const char *what, cy_rslt_t r)
{
    printf("ERREUR %s : 0x%08lx\r\n", what, (unsigned long)r);
    CY_ASSERT(0);
    for (;;) { }
}

static void emit_uart(const char *line, size_t len, void *user)
{
    (void)user;
    (void)len;
    printf("%s", line);
    cyhal_gpio_write(CYBSP_USER_LED,
                     da_last(&s_da)->p_drone >= 0.5f ? CYBSP_LED_STATE_ON : CYBSP_LED_STATE_OFF);
}

static void block_done(void)
{
    if (s_ready >= 0) s_overruns++;     /* la boucle n'a pas fini le precedent : on l'ecrase */
    s_ready = s_filling;
    s_filling ^= 1;
}

#if APP_MIC_ANALOG
/* ---------------------------------------------------------------- micro analogique (ADC SAR) */
static cyhal_adc_t s_adc;
static cyhal_adc_channel_t s_ch;

static void adc_cb(void *arg, cyhal_adc_event_t event)
{
    (void)arg;
    if (event & CYHAL_ADC_ASYNC_READ_COMPLETE) {
        block_done();
        cyhal_adc_read_async(&s_adc, BLOCK, s_buf[s_filling]);
    }
}

static void mic_start(void)
{
    cy_rslt_t r = cyhal_adc_init(&s_adc, APP_MIC_PIN, NULL);
    if (r != CY_RSLT_SUCCESS) fail("adc_init", r);
    r = cyhal_adc_channel_init_diff(&s_ch, &s_adc, APP_MIC_PIN, CYHAL_ADC_VNEG, NULL);
    if (r != CY_RSLT_SUCCESS) fail("adc_channel", r);
    r = cyhal_adc_set_sample_rate(&s_adc, DA_FS);
    if (r != CY_RSLT_SUCCESS) fail("adc_rate", r);
    cyhal_adc_register_callback(&s_adc, adc_cb, NULL);
    cyhal_adc_enable_event(&s_adc, CYHAL_ADC_ASYNC_READ_COMPLETE, CYHAL_ISR_PRIORITY_DEFAULT, true);
    r = cyhal_adc_read_async(&s_adc, BLOCK, s_buf[s_filling]);
    if (r != CY_RSLT_SUCCESS) fail("adc_read", r);
}

/* comptes ADC -> PCM 16 bits : on retire la composante continue (VDD/2) puis on amplifie */
static void to_pcm(const int32_t *in, int16_t *out)
{
    static int32_t dc = 0;              /* moyenne glissante en 1/256e de compte */
    static int dc_ready = 0;
    if (!dc_ready) { dc = in[0] * 256; dc_ready = 1; }
    for (uint32_t i = 0; i < BLOCK; i++) {
        dc += in[i] - dc / 256;
        int32_t y = (in[i] - dc / 256) * APP_ADC_GAIN;
        out[i] = (int16_t)(y > 32767 ? 32767 : (y < -32768 ? -32768 : y));
    }
}

#else
/* ---------------------------------------------------------------- micro PDM (bloc PDM-PCM) */
static cyhal_pdm_pcm_t s_pdm;
static cyhal_clock_t s_audio_clk, s_pll;

static void pdm_cb(void *arg, cyhal_pdm_pcm_event_t event)
{
    (void)arg;
    if (event & CYHAL_PDM_PCM_ASYNC_COMPLETE) {
        block_done();
        cyhal_pdm_pcm_read_async(&s_pdm, s_buf[s_filling], BLOCK);
    }
}

static void mic_start(void)
{
    /* horloge audio 24,576 MHz (multiple de 16 kHz x 64 x 24), comme les exemples Infineon PDM */
    cy_rslt_t r = cyhal_clock_reserve(&s_pll, &CYHAL_CLOCK_PLL[0]);   /* VERIFIER : PLL du 62S4 */
    if (r != CY_RSLT_SUCCESS) fail("pll", r);
    cyhal_clock_set_frequency(&s_pll, 24576000u, NULL);
    cyhal_clock_set_enabled(&s_pll, true, true);
    r = cyhal_clock_reserve(&s_audio_clk, &CYHAL_CLOCK_HF[1]);
    if (r != CY_RSLT_SUCCESS) fail("clk_hf1", r);
    cyhal_clock_set_source(&s_audio_clk, &s_pll);
    cyhal_clock_set_enabled(&s_audio_clk, true, true);

    const cyhal_pdm_pcm_cfg_t cfg = {
        .sample_rate     = DA_FS,
        .decimation_rate = 64,
        .mode            = CYHAL_PDM_PCM_MODE_LEFT,
        .word_length     = 16,
        .left_gain       = 0,
        .right_gain      = 0,
    };
    r = cyhal_pdm_pcm_init(&s_pdm, APP_PDM_DATA, APP_PDM_CLK, &s_audio_clk, &cfg);
    if (r != CY_RSLT_SUCCESS) fail("pdm_init (bloc PDM absent ? passer APP_MIC_ANALOG a 1)", r);
    cyhal_pdm_pcm_register_callback(&s_pdm, pdm_cb, NULL);
    cyhal_pdm_pcm_enable_event(&s_pdm, CYHAL_PDM_PCM_ASYNC_COMPLETE, CYHAL_ISR_PRIORITY_DEFAULT, true);
    cyhal_pdm_pcm_start(&s_pdm);
    r = cyhal_pdm_pcm_read_async(&s_pdm, s_buf[s_filling], BLOCK);
    if (r != CY_RSLT_SUCCESS) fail("pdm_read", r);
}
#endif

int main(void)
{
    cy_rslt_t r = cybsp_init();
    if (r != CY_RSLT_SUCCESS) CY_ASSERT(0);
    __enable_irq();

    r = cy_retarget_io_init(CYBSP_DEBUG_UART_TX, CYBSP_DEBUG_UART_RX, APP_BAUD);
    if (r != CY_RSLT_SUCCESS) CY_ASSERT(0);
    cyhal_gpio_init(CYBSP_USER_LED, CYHAL_GPIO_DIR_OUTPUT, CYHAL_GPIO_DRIVE_STRONG, CYBSP_LED_STATE_OFF);

    /* une ligne de presentation qui n'est pas une ligne $AUD : le PC l'ignore */
    printf("\r\n# SkyLoc audio PSoC 62S4, micro %s\r\n", APP_MIC_ANALOG ? "analogique A0" : "PDM");

    da_init(&s_da);
    mic_start();

    for (;;) {
        /* prendre le tampon pret et le liberer d'un coup, interruptions masquees ; s'il n'y en a pas,
         * dormir DANS la section critique : une interruption en attente reveille quand meme le coeur */
        uint32_t cs = cyhal_system_critical_section_enter();
        int idx = s_ready;
        s_ready = -1;
        if (idx < 0) cyhal_syspm_sleep();
        cyhal_system_critical_section_exit(cs);
        if (idx < 0) continue;

        /* copie immediate : le materiel ne reviendra sur ce tampon que dans ~16 ms */
        int16_t pcm[BLOCK];
#if APP_MIC_ANALOG
        to_pcm(s_buf[idx], pcm);
#else
        memcpy(pcm, s_buf[idx], sizeof pcm);
#endif
        da_push(&s_da, pcm, BLOCK, emit_uart, NULL);
    }
}
