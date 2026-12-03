#pragma once
#include <stdint.h>
#include <stdbool.h>
#include "esp_wifi.h"

// Shared by all three firmware roles.

// NVS + fast buffered USB console. Call first.
void board_init(void);

// Start the background task that prints queued CSI lines over USB.
void csi_output_start(void);

// Queue one CSI measurement for printing (safe to call from the Wi-Fi task).
// seq: packet sequence number (transmitter's counter, or a local counter).
void csi_output_push(uint32_t seq, const wifi_csi_info_t *info);

// Configure CSI capture (L-LTF, 64 subcarriers) with the given callback.
void csi_capture_start(wifi_csi_cb_t cb);

// Init Wi-Fi in station mode with power save off (not connected to anything yet).
void wifi_base_init(void);

// Periodically print dropped-line counts. Never returns.
void csi_monitor_loop(void);

// Role entry points (src/role_*.c).
void role_rx_hotspot(void);
void role_rx_espnow(void);
void role_tx_espnow(void);
