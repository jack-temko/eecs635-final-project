// Shared plumbing: USB output, CSI capture config, printing.
//
// Output line format (one per CSI measurement), used by every tool in tools/:
//
//   CSI,<seq>,<esp_us>,<rssi>,<rate>,<sig_mode>,<first_word_invalid>,<len>,<hex bytes>
//
// The hex payload is int8 pairs [imag, real] per subcarrier slot, in FFT order
// (0..N/2-1 then -N/2..-1). Its length says what it contains:
//   128 bytes  L-LTF, 20 MHz (64 slots)
//   256 bytes  L-LTF + HT-LTF, 20 MHz (64 + 64 slots)
//   384 bytes  L-LTF + HT-LTF, 40 MHz (64 + 128 slots)
// tools/csi_format.py decodes all three. Lines not starting with "CSI," are logs.

#include "csi_common.h"
#include "config.h"

#include <stdio.h>
#include <string.h>
#include <inttypes.h>

#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "freertos/queue.h"
#include "esp_event.h"
#include "esp_log.h"
#include "esp_netif.h"
#include "nvs_flash.h"
#include "driver/usb_serial_jtag.h"
#include "driver/usb_serial_jtag_vfs.h"

#define CSI_MAX_LEN  384   // L-LTF + 40 MHz HT-LTF (STBC frames, up to 612, are not enabled)
#define QUEUE_DEPTH  48

static const char *TAG = "csi";

typedef struct {
    uint32_t seq;
    uint32_t ts_us;
    int8_t   rssi;
    uint8_t  rate;
    uint8_t  sig_mode;
    uint8_t  first_word_invalid;
    uint16_t len;
    int8_t   buf[CSI_MAX_LEN];
} csi_pkt_t;

static QueueHandle_t s_queue;
static volatile uint32_t s_dropped;

void board_init(void)
{
    esp_err_t err = nvs_flash_init();
    if (err == ESP_ERR_NVS_NO_FREE_PAGES || err == ESP_ERR_NVS_NEW_VERSION_FOUND) {
        ESP_ERROR_CHECK(nvs_flash_erase());
        err = nvs_flash_init();
    }
    ESP_ERROR_CHECK(err);

    // Buffered, interrupt-driven USB output. The default console path is
    // polled and can't keep up with ~30 KB/s of CSI text.
    usb_serial_jtag_driver_config_t usb_cfg = {
        .tx_buffer_size = 16384,
        .rx_buffer_size = 256,
    };
    ESP_ERROR_CHECK(usb_serial_jtag_driver_install(&usb_cfg));
    usb_serial_jtag_vfs_use_driver();
}

static void print_task(void *arg)
{
    static const char hex[] = "0123456789abcdef";
    static char line[64 + CSI_MAX_LEN * 2 + 2];
    csi_pkt_t p;

    while (true) {
        xQueueReceive(s_queue, &p, portMAX_DELAY);
        int n = snprintf(line, sizeof(line),
                         "CSI,%" PRIu32 ",%" PRIu32 ",%d,%u,%u,%u,%u,",
                         p.seq, p.ts_us, p.rssi, p.rate, p.sig_mode,
                         p.first_word_invalid, p.len);
        for (int i = 0; i < p.len; i++) {
            uint8_t b = (uint8_t)p.buf[i];
            line[n++] = hex[b >> 4];
            line[n++] = hex[b & 0xf];
        }
        line[n++] = '\n';
        fwrite(line, 1, n, stdout);
        fflush(stdout);
    }
}

void csi_output_start(void)
{
    s_queue = xQueueCreate(QUEUE_DEPTH, sizeof(csi_pkt_t));
    xTaskCreate(print_task, "csi_print", 4096, NULL, 5, NULL);
}

void csi_output_push(uint32_t seq, const wifi_csi_info_t *info)
{
    csi_pkt_t p;
    p.seq = seq;
    p.ts_us = info->rx_ctrl.timestamp;
    p.rssi = info->rx_ctrl.rssi;
    p.rate = info->rx_ctrl.rate;
    p.sig_mode = info->rx_ctrl.sig_mode;
    p.first_word_invalid = info->first_word_invalid;
    p.len = info->len > CSI_MAX_LEN ? CSI_MAX_LEN : info->len;
    memcpy(p.buf, info->buf, p.len);
    if (xQueueSend(s_queue, &p, 0) != pdTRUE) s_dropped++;
}

void wifi_base_init(void)
{
    ESP_ERROR_CHECK(esp_netif_init());
    ESP_ERROR_CHECK(esp_event_loop_create_default());
    esp_netif_create_default_wifi_sta();
    wifi_init_config_t cfg = WIFI_INIT_CONFIG_DEFAULT();
    ESP_ERROR_CHECK(esp_wifi_init(&cfg));
    ESP_ERROR_CHECK(esp_wifi_set_storage(WIFI_STORAGE_RAM));
    ESP_ERROR_CHECK(esp_wifi_set_mode(WIFI_MODE_STA));
    ESP_ERROR_CHECK(esp_wifi_start());
    ESP_ERROR_CHECK(esp_wifi_set_ps(WIFI_PS_NONE));  // power save drops packets
}

// Apply a CSI config. merge: average L-LTF into HT-LTF; shift < 0: automatic
// scaling, 0..15: manual scaling with that left shift.
static void csi_apply_config(bool merge, int shift)
{
    wifi_csi_config_t c = {
        .lltf_en = true,           // legacy LTF: 64 subcarriers, present on every frame
        .htltf_en = CSI_USE_HTLTF, // 802.11n LTF: 56 (20 MHz) or 114 (40 MHz) usable subcarriers
        .stbc_htltf2_en = false,
        .ltf_merge_en = merge,
        .channel_filter_en = false,
        .manu_scale = shift >= 0,
        .shift = shift >= 0 ? shift : 0,
    };
    ESP_ERROR_CHECK(esp_wifi_set_csi_config(&c));
}

// Serial commands from the laptop (tools/scale_sweep.py):
//   "CFG <merge 0|1> <shift -1..15>\n"  -> reply "CFG_OK,<merge>,<shift>"
static void cmd_task(void *arg)
{
    char line[48];
    int n = 0;
    uint8_t ch;
    while (true) {
        if (usb_serial_jtag_read_bytes(&ch, 1, portMAX_DELAY) != 1) continue;
        if (ch != 10 && ch != 13) {
            if (n < (int)sizeof(line) - 1) line[n++] = ch;
            continue;
        }
        line[n] = 0;
        n = 0;
        int merge, shift;
        if (sscanf(line, "CFG %d %d", &merge, &shift) == 2 && shift >= -1 && shift <= 15) {
            csi_apply_config(merge != 0, shift);
            printf("CFG_OK,%d,%d\n", merge != 0, shift);
            fflush(stdout);
        }
    }
}

void csi_capture_start(wifi_csi_cb_t cb)
{
    csi_apply_config(true, -1);
    ESP_ERROR_CHECK(esp_wifi_set_csi_rx_cb(cb, NULL));
    ESP_ERROR_CHECK(esp_wifi_set_csi(true));
    xTaskCreate(cmd_task, "csi_cmd", 3072, NULL, 3, NULL);
}

void csi_monitor_loop(void)
{
    while (true) {
        vTaskDelay(pdMS_TO_TICKS(5000));
        if (s_dropped) {
            ESP_LOGW(TAG, "dropped %" PRIu32 " CSI lines (serial too slow)", s_dropped);
            s_dropped = 0;
        }
    }
}
