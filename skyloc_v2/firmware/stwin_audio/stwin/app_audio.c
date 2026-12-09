/*
 * app_audio.c : couche carte STWIN (STEVAL-STWINKT1 / KT1B) du detecteur acoustique de drone.
 *
 *   micro numerique IMP34DT05 --DFSDM/DMA--> PCM 16 kHz --> drone_audio --> USB CDC ($AUD)
 *
 * A integrer dans un projet STM32CubeIDE qui contient deja :
 *   - le BSP STWIN (Drivers/BSP/STWIN : STWIN_audio.c/.h), fourni par STSW-STWINKT01
 *     ou FP-SNS-DATALOG1 ;
 *   - l'USB Device en classe CDC (Middlewares/ST/STM32_USB_Device_Library + usbd_cdc_if.c).
 * Puis, dans main.c :
 *     USER CODE BEGIN 2      app_audio_init();
 *     USER CODE BEGIN 3      app_audio_loop();      (dans le while(1))
 * Voir ../README.md pour la procedure complete.
 *
 * ATTENTION : ce fichier n'a pas pu etre compile pour la carte (pas de chaine ARM ni de BSP sur
 * le poste ou il a ete ecrit). Les noms marques VERIFIER sont ceux du BSP STWIN habituel :
 * comparer avec STWIN_audio.h de votre version et corriger si besoin.
 */
#include <string.h>

#include "main.h"
#include "STWIN_audio.h"        /* BSP STWIN */
#include "usbd_cdc_if.h"        /* CDC_Transmit_FS, genere par CubeMX */
#include "drone_audio.h"

/* ---------------------------------------------------------------- reglages carte (VERIFIER) */
#ifndef APP_AUDIO_INSTANCE
#define APP_AUDIO_INSTANCE   1U                     /* VERIFIER : instance du micro numerique */
#endif
#ifndef APP_AUDIO_DEVICE
#define APP_AUDIO_DEVICE     AUDIO_IN_DIGITAL_MIC   /* VERIFIER : nom dans STWIN_audio.h */
#endif
#ifndef APP_AUDIO_VOLUME
#define APP_AUDIO_VOLUME     64U                    /* gain numerique du BSP (0..100) */
#endif
/* LED optionnelle : allumee quand p_drone >= 50 %. Ex. : BSP_LED_On(LED1) (VERIFIER). */
#ifndef APP_LED_ON
#define APP_LED_ON()         ((void)0)
#define APP_LED_OFF()        ((void)0)
#endif

/* Le BSP remplit ce tampon en continu (DMA circulaire) et appelle les callbacks a chaque moitie.
 * 2 x 16 ms a 16 kHz mono = 2 x 256 echantillons. */
#define HALF_SAMPLES   256U
static int16_t s_dma[2U * HALF_SAMPLES];

/* File de moities pretes : l'interruption ne fait que copier, le calcul est dans la boucle. */
#define QUEUE_LEN      8U                            /* 128 ms de marge */
static int16_t s_queue[QUEUE_LEN][HALF_SAMPLES];
static volatile uint32_t s_head, s_tail, s_overruns;

static da_state_t s_da;

static void enqueue(const int16_t *src)
{
    uint32_t next = (s_head + 1U) % QUEUE_LEN;
    if (next == s_tail) {            /* le calcul est en retard : on perd ce bloc */
        s_overruns++;
        return;
    }
    memcpy(s_queue[s_head], src, sizeof s_queue[0]);
    s_head = next;
}

/* Callbacks du BSP STWIN (appeles sous interruption DMA). VERIFIER leur nom dans STWIN_audio.h. */
void BSP_AUDIO_IN_HalfTransfer_CallBack(uint32_t Instance)
{
    if (Instance == APP_AUDIO_INSTANCE) enqueue(&s_dma[0]);
}

void BSP_AUDIO_IN_TransferComplete_CallBack(uint32_t Instance)
{
    if (Instance == APP_AUDIO_INSTANCE) enqueue(&s_dma[HALF_SAMPLES]);
}

/* Envoi USB : CDC_Transmit_FS refuse tant que l'envoi precedent n'est pas fini. */
static void emit_usb(const char *line, size_t len, void *user)
{
    (void)user;
    uint32_t t0 = HAL_GetTick();
    while (CDC_Transmit_FS((uint8_t *)line, (uint16_t)len) == USBD_BUSY) {
        if (HAL_GetTick() - t0 > 20U) return;        /* PC non connecte : on n'attend pas */
    }
    if (da_last(&s_da)->p_drone >= 0.5f) APP_LED_ON(); else APP_LED_OFF();
}

void app_audio_init(void)
{
    da_init(&s_da);

    BSP_AUDIO_Init_t cfg;
    cfg.Device        = APP_AUDIO_DEVICE;
    cfg.SampleRate    = AUDIO_FREQUENCY_16K;
    cfg.BitsPerSample = AUDIO_RESOLUTION_16b;
    cfg.ChannelsNbr   = 1U;
    cfg.Volume        = APP_AUDIO_VOLUME;
    if (BSP_AUDIO_IN_Init(APP_AUDIO_INSTANCE, &cfg) != BSP_ERROR_NONE) Error_Handler();
    if (BSP_AUDIO_IN_Record(APP_AUDIO_INSTANCE, (uint8_t *)s_dma, sizeof s_dma) != BSP_ERROR_NONE)
        Error_Handler();
}

void app_audio_loop(void)
{
    while (s_tail != s_head) {
        da_push(&s_da, s_queue[s_tail], HALF_SAMPLES, emit_usb, NULL);
        s_tail = (s_tail + 1U) % QUEUE_LEN;
    }
}

/* Pour le debug (fenetre « Live Expressions » de CubeIDE) */
uint32_t app_audio_overruns(void) { return s_overruns; }
