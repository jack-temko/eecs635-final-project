// Two-board setup over ESP-NOW (no Wi-Fi network involved).
//
// tx:  broadcasts a small ESP-NOW packet TX_RATE_HZ times per second on a fixed
//      channel, PHY rate and power. LED blinks once per second while sending.
// rx:  listens on the same channel. Every packet carrying our CSI_MAGIC gives one
//      CSI line; <seq> in the line is the transmitter's counter, so gaps = lost
//      packets and several receivers can be lined up by seq later.
//      The receiver locks onto the first transmitter it hears (MAC is printed).
// trx: both at once, flashed on BOTH boards. Each board broadcasts its own packets
//      and prints the CSI of the other board's packets, so plugging both boards into
//      the laptop records the link in both directions at once.

#include "csi_common.h"
#include "config.h"

#include <string.h>
#include <inttypes.h>
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "esp_log.h"
#include "esp_mac.h"
#include "esp_now.h"
#include "esp_timer.h"
#include "esp_random.h"
#include "driver/gpio.h"

#define LED_GPIO 21   // XIAO ESP32-S3 user LED (active low)

#if defined(CSI_ROLE_TX) || defined(CSI_ROLE_RX) || defined(CSI_ROLE_TRX)
static void radio_init(void)
{
    wifi_base_init();
    ESP_ERROR_CHECK(esp_wifi_set_bandwidth(WIFI_IF_STA,
                                           CSI_BANDWIDTH_MHZ == 40 ? WIFI_BW_HT40 : WIFI_BW_HT20));
    ESP_ERROR_CHECK(esp_wifi_set_channel(CSI_CHANNEL, CSI_SECOND_CHAN));
    ESP_ERROR_CHECK(esp_now_init());
}

static void print_identity(const char *tag, const char *role)
{
    uint8_t mac[6];
    ESP_ERROR_CHECK(esp_wifi_get_mac(WIFI_IF_STA, mac));
    ESP_LOGW(tag, "%s ready: MAC " MACSTR ", channel %d%s, %d MHz, %s, %d Hz", role, MAC2STR(mac),
             CSI_CHANNEL,
             CSI_SECOND_CHAN == WIFI_SECOND_CHAN_ABOVE ? "+above" :
             CSI_SECOND_CHAN == WIFI_SECOND_CHAN_BELOW ? "+below" : "",
             CSI_BANDWIDTH_MHZ, CSI_USE_HTLTF ? "L-LTF+HT-LTF" : "L-LTF", TX_RATE_HZ);
}
#endif

// ======================================================================= tx
#if defined(CSI_ROLE_TX) || defined(CSI_ROLE_TRX)

static const char *TAG_TX = "tx";
static uint8_t s_bcast[6] = {0xff, 0xff, 0xff, 0xff, 0xff, 0xff};

static void tx_setup(void)
{
    ESP_ERROR_CHECK(esp_wifi_set_max_tx_power(TX_POWER_QDBM));

    esp_now_peer_info_t peer = {0};
    memcpy(peer.peer_addr, s_bcast, 6);   // broadcast: any receiver can listen
    peer.channel = CSI_CHANNEL;
    peer.ifidx = WIFI_IF_STA;
    ESP_ERROR_CHECK(esp_now_add_peer(&peer));

    // Fixed PHY mode + rate so every session's packets look the same on air.
    esp_now_rate_config_t rate = {
        .phymode = CSI_BANDWIDTH_MHZ == 40 ? WIFI_PHY_MODE_HT40 : WIFI_PHY_MODE_HT20,
        .rate = TX_PHY_RATE,
        .ersu = false,
        .dcm = false,
    };
    ESP_ERROR_CHECK(esp_now_set_peer_rate_config(peer.peer_addr, &rate));

    gpio_reset_pin(LED_GPIO);
    gpio_set_direction(LED_GPIO, GPIO_MODE_OUTPUT);
}

static void tx_loop(void *arg)
{
    csi_tx_payload_t pl = {.magic = CSI_MAGIC, .seq = 0};
    const TickType_t period = pdMS_TO_TICKS(1000 / TX_RATE_HZ);
    TickType_t last = xTaskGetTickCount();
    uint32_t errors = 0, window_sent = 0;
    int64_t window_t0 = esp_timer_get_time();

    while (true) {
        vTaskDelayUntil(&last, period);
#if defined(CSI_ROLE_TRX)
        // Two boards booted together send on the same 10 ms grid; a board misses the
        // other's frame while it is switching back from transmitting. Random 0-3 ms
        // jitter per packet keeps the two schedules from lining up.
        vTaskDelay(pdMS_TO_TICKS(esp_random() % 4));
#endif
        pl.tx_us = (uint32_t)esp_timer_get_time();
        if (esp_now_send(s_bcast, (const uint8_t *)&pl, sizeof(pl)) != ESP_OK) {
            errors++;
        }
        pl.seq++;
        window_sent++;
        gpio_set_level(LED_GPIO, (pl.seq % TX_RATE_HZ) < (TX_RATE_HZ / 10) ? 0 : 1);  // short blink each second

        int64_t now = esp_timer_get_time();
        if (now - window_t0 >= 5000000) {
#if defined(CSI_ROLE_TX)   // a trx board keeps its USB output for CSI lines
            ESP_LOGW(TAG_TX, "sent %" PRIu32 " packets total, %.0f pkt/s, %" PRIu32 " send errors",
                     pl.seq, window_sent * 1e6 / (double)(now - window_t0), errors);
#else
            if (errors) ESP_LOGW(TAG_TX, "%" PRIu32 " send errors in 5 s", errors);
#endif
            window_sent = 0;
            errors = 0;
            window_t0 = now;
        }
    }
}
#endif

#if defined(CSI_ROLE_TX)
void role_tx_espnow(void)
{
    radio_init();
    tx_setup();
    esp_log_level_set("*", ESP_LOG_WARN);
    print_identity(TAG_TX, "transmitter");
    tx_loop(NULL);
}
#else
void role_tx_espnow(void) {}
#endif

// ======================================================================= rx
#if defined(CSI_ROLE_RX) || defined(CSI_ROLE_TRX)

static const char *TAG_RX = "rx";
static uint8_t s_tx_mac[6];
static volatile bool s_locked;
static volatile uint32_t s_rx_count;

// Find our payload inside the received frame (it sits after the 802.11 and
// ESP-NOW vendor headers; searching avoids depending on their exact layout).
static const csi_tx_payload_t *find_payload(const uint8_t *p, uint16_t len)
{
    if (!p) return NULL;
    for (int i = 0; i + (int)sizeof(csi_tx_payload_t) <= len; i++) {
        uint32_t m;
        memcpy(&m, p + i, 4);
        if (m == CSI_MAGIC) return (const csi_tx_payload_t *)(p + i);
    }
    return NULL;
}

static void csi_cb(void *ctx, wifi_csi_info_t *info)
{
    if (!info || !info->buf) return;
    if (s_locked && memcmp(info->mac, s_tx_mac, 6) != 0) return;
    const csi_tx_payload_t *pl = find_payload(info->payload, info->payload_len);
    if (!pl) return;   // not one of our transmitters' packets
    if (!s_locked) {
        memcpy(s_tx_mac, info->mac, 6);
        s_locked = true;
    }
    uint32_t seq;
    memcpy(&seq, &pl->seq, 4);
    csi_output_push(seq, info);
    s_rx_count++;
}

static void rx_setup(void)
{
    // Promiscuous mode makes sure every frame on the channel reaches the CSI
    // engine; the callback above keeps only the other board's packets.
    wifi_promiscuous_filter_t f = {.filter_mask = WIFI_PROMIS_FILTER_MASK_MGMT | WIFI_PROMIS_FILTER_MASK_DATA};
    ESP_ERROR_CHECK(esp_wifi_set_promiscuous_filter(&f));
    ESP_ERROR_CHECK(esp_wifi_set_promiscuous(true));
    csi_capture_start(csi_cb);
}

static void rx_monitor(void)
{
    bool announced = false;
    uint32_t last = 0;
    while (true) {
        vTaskDelay(pdMS_TO_TICKS(5000));
        uint32_t n = s_rx_count;
        if (s_locked && !announced) {
            ESP_LOGW(TAG_RX, "locked onto transmitter " MACSTR, MAC2STR(s_tx_mac));
            announced = true;
        }
        if (n == last) {
            ESP_LOGW(TAG_RX, "no packets from a transmitter in 5 s - is it powered and on channel %d?",
                     CSI_CHANNEL);
        }
        last = n;
    }
}
#endif

#if defined(CSI_ROLE_RX)
void role_rx_espnow(void)
{
    radio_init();
    rx_setup();
    esp_log_level_set("*", ESP_LOG_WARN);
    print_identity(TAG_RX, "receiver");
    rx_monitor();
}
#elif defined(CSI_ROLE_TRX)
void role_rx_espnow(void)   // trx: send and receive on one board
{
    radio_init();
    tx_setup();
    rx_setup();
    esp_log_level_set("*", ESP_LOG_WARN);
    print_identity(TAG_RX, "transceiver");
    xTaskCreate(tx_loop, "tx", 4096, NULL, 6, NULL);
    rx_monitor();
}
#else
void role_rx_espnow(void) {}
#endif
