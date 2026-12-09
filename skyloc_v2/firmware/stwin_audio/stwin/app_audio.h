#ifndef APP_AUDIO_H
#define APP_AUDIO_H

#include <stdint.h>

void app_audio_init(void);       /* apres l'init USB, dans USER CODE BEGIN 2 */
void app_audio_loop(void);       /* dans le while(1), USER CODE BEGIN 3 */
uint32_t app_audio_overruns(void);

#endif
