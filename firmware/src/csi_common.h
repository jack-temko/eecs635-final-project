#pragma once
#include <stdint.h>
#include <stdbool.h>
#include <stddef.h>
#include "esp_wifi.h"

// Shared by all three firmware roles.

// NVS + fast buffered USB console. Call first.
void board_init(void);

// Start the background task that prints queued CSI lines over USB.
void csi_output_start(void);

// Queue one CSI measurement for printing (safe to call from the Wi-Fi task).
// seq: packet sequence number (transmitter's counter, or a local counter).
void csi_output_push(uint32_t seq, const wifi_csi_info_t *info);

// Blink the LED: count blinks of on_ms each (queued, returns at once).
void led_blink(int count, int on_ms);

// Configure CSI capture (L-LTF, 64 subcarriers) with the given callback.
void csi_capture_start(wifi_csi_cb_t cb);

// Init Wi-Fi in station mode with power save off (not connected to anything yet).
void wifi_base_init(void);

// Receiver: which transmitter it locked onto, as "key=value," fields for the INFO line, and
// RELOCK (choose the strongest transmitter again). src/role_espnow.c.
void rx_lock_info(char *buf, size_t n);
void rx_relock(void);

// Role entry points (src/role_*.c).
void role_rx_espnow(void);
void role_tx_espnow(void);
