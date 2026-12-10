// On-chip gesture recognition task (build env "rxchip", -DCHIP_INFER=1). See chip_task.c.
#pragma once
#include <stdint.h>
#include "esp_wifi.h"

void chip_task_start(void);                              // allocates in PSRAM, starts the task on core 1
void chip_feed(uint32_t seq, const wifi_csi_info_t *info);   // from the Wi-Fi callback
void chip_request_selftest(void);
void chip_request_reset(void);
void chip_set_led(int on);
int chip_ready(void);
