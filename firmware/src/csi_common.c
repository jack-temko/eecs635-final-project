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
#if CHIP_INFER
#include "chip_task.h"
#include "chip_infer.h"
#endif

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
#include "driver/gpio.h"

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
    int8_t   noise_floor;
    uint16_t len;
    int8_t   buf[CSI_MAX_LEN];
} csi_pkt_t;

static QueueHandle_t s_queue;
static volatile uint32_t s_dropped;
static volatile int s_raw = 1;          // RAW 0: stop sending CSI frames (the on-chip build still decides)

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
    // Send bytes as-is: the default turns every 0x0A into "\r\n", which corrupts
    // binary frames (log lines still end in \n, which every tool accepts).
    usb_serial_jtag_vfs_set_tx_line_endings(ESP_LINE_ENDINGS_LF);
}

#if CSI_TEXT_OUTPUT
// Text output: one "CSI,..." hex line per measurement (the original format).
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
        line[n++] = '
';
        fwrite(line, 1, n, stdout);
        fflush(stdout);
    }
}
#else
// Binary output (default): half the bytes of hex text. Frame layout, little-endian:
//   0xC5 0x1A                       sync (never appears in the ASCII log lines)
//   u16 len                         CSI payload bytes
//   u32 seq, u32 ts_us
//   i8 rssi, u8 rate, u8 sig_mode, u8 first_word_invalid, i8 noise_floor (dBm)
//   len bytes                       CSI payload (int8 [imag, real] pairs)
//   u8 checksum                     sum of every byte after the sync, mod 256
// tools/csi_stream.py turns frames back into the same "CSI,..." lines, so recordings
// and every analysis tool are unchanged. Log lines stay plain text in between.
static void print_task(void *arg)
{
    static uint8_t frame[2 + 15 + CSI_MAX_LEN + 1];
    csi_pkt_t p;

    while (true) {
        xQueueReceive(s_queue, &p, portMAX_DELAY);
        uint8_t *f = frame;
        *f++ = 0xC5;
        *f++ = 0x1A;
        memcpy(f, &p.len, 2);   f += 2;
        memcpy(f, &p.seq, 4);   f += 4;
        memcpy(f, &p.ts_us, 4); f += 4;
        *f++ = (uint8_t)p.rssi;
        *f++ = p.rate;
        *f++ = p.sig_mode;
        *f++ = p.first_word_invalid;
        *f++ = (uint8_t)p.noise_floor;
        memcpy(f, p.buf, p.len); f += p.len;
        uint8_t sum = 0;
        for (const uint8_t *q = frame + 2; q < f; q++) sum += *q;
        *f++ = sum;
        fwrite(frame, 1, f - frame, stdout);
        fflush(stdout);
    }
}
#endif

void csi_output_start(void)
{
    s_queue = xQueueCreate(QUEUE_DEPTH, sizeof(csi_pkt_t));
    xTaskCreate(print_task, "csi_print", 4096, NULL, 5, NULL);
}

void csi_output_push(uint32_t seq, const wifi_csi_info_t *info)
{
#if CHIP_INFER
    chip_feed(seq, info);               // the on-chip gesture recognition (chip_task.c)
#endif
    if (!s_raw) return;
    csi_pkt_t p;
    p.seq = seq;
    p.ts_us = info->rx_ctrl.timestamp;
    p.rssi = info->rx_ctrl.rssi;
    p.rate = info->rx_ctrl.rate;
    p.sig_mode = info->rx_ctrl.sig_mode;
    p.first_word_invalid = info->first_word_invalid;
    p.noise_floor = info->rx_ctrl.noise_floor;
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

#if defined(CSI_ROLE_RX)
#define ROLE_NAME "rx"
#else
#define ROLE_NAME "tx"
#endif

// One line describing this build; the recorder saves it in every session's meta.json.
// Receiver: also which transmitter it locked onto (rx_lock_info, role_espnow.c).
static void print_info(void)
{
    char lock[200] = "", chip[200] = "";
#if defined(CSI_ROLE_RX)
    rx_lock_info(lock, sizeof(lock));
#endif
#if CHIP_INFER
    if (chip_ready()) chip_model_info(chip, sizeof(chip));
    else snprintf(chip, sizeof(chip), "chip=0,chip_error=no PSRAM,");
#endif
    printf("INFO,role=%s,bandwidth_mhz=%d,channel=%d,second=%s,htltf=%d,tx_rate_hz=%d,output=%s,raw=%d,blink=1,"
           "%s%sbuilt=%s %s\n",
           ROLE_NAME, CSI_BANDWIDTH_MHZ, CSI_CHANNEL,
           CSI_SECOND_CHAN == WIFI_SECOND_CHAN_ABOVE ? "above" :
           CSI_SECOND_CHAN == WIFI_SECOND_CHAN_BELOW ? "below" : "none",
           CSI_USE_HTLTF, TX_RATE_HZ, CSI_TEXT_OUTPUT ? "text" : "binary", s_raw, lock, chip, __DATE__, __TIME__);
    fflush(stdout);
}

#if defined(CSI_ROLE_RX)
// Channel survey: listen on each 2.4 GHz channel for SCAN_MS and count other people's
// traffic (our own rig's packets are skipped). CSI output pauses during the scan.
#define SCAN_MS 1500
static volatile uint32_t s_scan_frames, s_scan_bytes;
static volatile int s_scan_max_rssi;

static void scan_cb(void *buf, wifi_promiscuous_pkt_type_t type)
{
    const wifi_promiscuous_pkt_t *pkt = buf;
    const uint8_t *p = pkt->payload;
    uint16_t len = pkt->rx_ctrl.sig_len;
    for (int i = 0; i + 4 <= len && i < 64; i++) {      // skip our transmitter's packets
        uint32_t m;
        memcpy(&m, p + i, 4);
        if (m == CSI_MAGIC) return;
    }
    s_scan_frames++;
    s_scan_bytes += len;
    if (pkt->rx_ctrl.rssi > s_scan_max_rssi) s_scan_max_rssi = pkt->rx_ctrl.rssi;
}

static void channel_scan(void)
{
    ESP_ERROR_CHECK(esp_wifi_set_csi(false));
    wifi_promiscuous_filter_t all = {.filter_mask = WIFI_PROMIS_FILTER_MASK_ALL};
    ESP_ERROR_CHECK(esp_wifi_set_promiscuous_filter(&all));
    ESP_ERROR_CHECK(esp_wifi_set_promiscuous_rx_cb(scan_cb));
    ESP_ERROR_CHECK(esp_wifi_set_bandwidth(WIFI_IF_STA, WIFI_BW_HT20));
    for (int ch = 1; ch <= 13; ch++) {
        if (esp_wifi_set_channel(ch, WIFI_SECOND_CHAN_NONE) != ESP_OK) continue;
        s_scan_frames = s_scan_bytes = 0;
        s_scan_max_rssi = -127;
        vTaskDelay(pdMS_TO_TICKS(SCAN_MS));
        printf("SCAN,%d,%" PRIu32 ",%" PRIu32 ",%d\n", ch, s_scan_frames, s_scan_bytes,
               s_scan_frames ? s_scan_max_rssi : 0);
        fflush(stdout);
    }
    ESP_ERROR_CHECK(esp_wifi_set_promiscuous_rx_cb(NULL));
    wifi_promiscuous_filter_t f = {.filter_mask = WIFI_PROMIS_FILTER_MASK_MGMT | WIFI_PROMIS_FILTER_MASK_DATA};
    ESP_ERROR_CHECK(esp_wifi_set_promiscuous_filter(&f));
    ESP_ERROR_CHECK(esp_wifi_set_bandwidth(WIFI_IF_STA, CSI_BANDWIDTH_MHZ == 40 ? WIFI_BW_HT40 : WIFI_BW_HT20));
    ESP_ERROR_CHECK(esp_wifi_set_channel(CSI_CHANNEL, CSI_SECOND_CHAN));
    ESP_ERROR_CHECK(esp_wifi_set_csi(true));
    printf("SCAN_DONE\n");
    fflush(stdout);
}
#endif

// LED feedback for the live gesture detector (tools/gesture_live.py): "BLINK <count> <on_ms>".
// The blinks run on their own task, so a long blink never holds up the serial commands or CSI.
#define LED_GPIO 21   // XIAO ESP32-S3 user LED (active low)
typedef struct { uint8_t count; uint16_t on_ms; } blink_t;
static QueueHandle_t blink_q;

void led_blink(int count, int on_ms)
{
    blink_t b = {.count = (uint8_t)count, .on_ms = (uint16_t)on_ms};
    if (blink_q) xQueueSend(blink_q, &b, 0);           // full queue (4 patterns waiting): drop it
}

static void led_task(void *arg)
{
    blink_t b;                                         // pin set up by csi_capture_start (its log
    while (true) {                                     // call overflowed this small stack)
        if (xQueueReceive(blink_q, &b, portMAX_DELAY) != pdTRUE) continue;
        for (int i = 0; i < b.count; i++) {
            gpio_set_level(LED_GPIO, 0);
            vTaskDelay(pdMS_TO_TICKS(b.on_ms));
            gpio_set_level(LED_GPIO, 1);
            vTaskDelay(pdMS_TO_TICKS(i + 1 < b.count ? 200 : 400));   // gap between blinks / after a pattern
        }
    }
}

// Serial commands from the laptop:
//   "CFG <merge 0|1> <shift -1..15>\n"  -> reply "CFG_OK,<merge>,<shift>"
//   "INFO"                              -> one "INFO,..." line with this build's settings (receiver:
//                                          tx=<locked transmitter>,tx_rssi,others,other_rssi,other_pps,...)
//   "RELOCK"                            -> receiver: choose the strongest transmitter again (~2 s)
//   "SCAN"                              -> "SCAN,<ch>,<frames>,<bytes>,<max rssi>" per channel, then SCAN_DONE
//   "BLINK <count 1..5> <on_ms 20..3000>" -> blink the LED (queued), reply "BLINK_OK,<count>,<on_ms>"
//   "RAW <0|1>"                         -> stop / resume the CSI frames, reply "RAW_OK,<0|1>"
// On-chip build (rxchip) only (chip_task.c):
//   "SELFTEST"                          -> run the nets on the built-in test windows: "SELFTEST,..."
//   "CHIPRESET"                         -> new room / person: re-measure the room, reset the statistics
//   "LED <0|1>"                         -> blink on the chip's own gestures (default 1)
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
        int merge, shift, count, on_ms, onoff;
        if (sscanf(line, "RAW %d", &onoff) == 1) {
            s_raw = onoff != 0;
            printf("RAW_OK,%d\n", s_raw);
            fflush(stdout);
            continue;
        }
#if CHIP_INFER
        if (strcmp(line, "SELFTEST") == 0) {
            chip_request_selftest();
            continue;
        }
        if (strcmp(line, "CHIPRESET") == 0) {
            chip_request_reset();
            continue;
        }
        if (sscanf(line, "LED %d", &onoff) == 1) {
            chip_set_led(onoff != 0);
            printf("LED_OK,%d\n", onoff != 0);
            fflush(stdout);
            continue;
        }
#endif
        if (sscanf(line, "BLINK %d %d", &count, &on_ms) == 2 && count >= 1 && count <= 5 &&
            on_ms >= 20 && on_ms <= 3000) {
            blink_t b = {.count = (uint8_t)count, .on_ms = (uint16_t)on_ms};
            xQueueSend(blink_q, &b, 0);                // full queue (4 patterns waiting): drop it
            printf("BLINK_OK,%d,%d\n", count, on_ms);
            fflush(stdout);
            continue;
        }
        if (strcmp(line, "INFO") == 0) {
            print_info();
            continue;
        }
#if defined(CSI_ROLE_RX)
        if (strcmp(line, "SCAN") == 0) {
            channel_scan();
            continue;
        }
        if (strcmp(line, "RELOCK") == 0) {
            rx_relock();
            printf("RELOCK_OK\n");
            fflush(stdout);
            continue;
        }
#endif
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
    gpio_reset_pin(LED_GPIO);
    gpio_set_direction(LED_GPIO, GPIO_MODE_OUTPUT);
    gpio_set_level(LED_GPIO, 1);                       // off
    blink_q = xQueueCreate(4, sizeof(blink_t));
    xTaskCreate(led_task, "led", 3072, NULL, 2, NULL);
    xTaskCreate(cmd_task, "csi_cmd", 3072, NULL, 3, NULL);
}

