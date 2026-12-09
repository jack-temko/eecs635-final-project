// Two-board setup over ESP-NOW (no Wi-Fi network involved).
//
// tx:  broadcasts a small ESP-NOW packet TX_RATE_HZ times per second on a fixed
//      channel, PHY rate and power. LED blinks once per second while sending.
// rx:  listens on the same channel. Every packet carrying our CSI_MAGIC gives one
//      CSI line; <seq> in the line is the transmitter's counter, so gaps = lost
//      packets and several receivers can be lined up by seq later.
//      Several rigs can share a channel, so the receiver listens for LOCK_LISTEN_MS after
//      boot (or a RELOCK command) and locks onto the strongest transmitter: its own, 34 cm
//      away. The INFO reply names it and any other transmitters heard.
// trx: both at once, flashed on BOTH boards. Each board broadcasts its own packets
//      and prints the CSI of the other board's packets, so plugging both boards into
//      the laptop records the link in both directions at once.

#include "csi_common.h"
#include "config.h"

#include <stdio.h>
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

#if defined(CSI_ROLE_TX) || defined(CSI_ROLE_RX)
static void radio_init(void)
{
    wifi_base_init();
    ESP_ERROR_CHECK(esp_wifi_set_bandwidth(WIFI_IF_STA, WIFI_BW_HT40));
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
#if defined(CSI_ROLE_TX)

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
        .phymode = WIFI_PHY_MODE_HT40,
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
        pl.tx_us = (uint32_t)esp_timer_get_time();
        if (esp_now_send(s_bcast, (const uint8_t *)&pl, sizeof(pl)) != ESP_OK) {
            errors++;
        }
        pl.seq++;
        window_sent++;
        gpio_set_level(LED_GPIO, (pl.seq % TX_RATE_HZ) < (TX_RATE_HZ / 10) ? 0 : 1);  // short blink each second

        int64_t now = esp_timer_get_time();
        if (now - window_t0 >= 5000000) {
            ESP_LOGW(TAG_TX, "sent %" PRIu32 " packets total, %.0f pkt/s, %" PRIu32 " send errors",
                     pl.seq, window_sent * 1e6 / (double)(now - window_t0), errors);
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
#if defined(CSI_ROLE_RX)

static const char *TAG_RX = "rx";

// Which transmitter is ours: every rig runs this firmware (same channel, same CSI_MAGIC), so for
// LOCK_LISTEN_MS after the first packet the receiver tracks every transmitter it hears, then locks
// onto the one with the strongest mean RSSI. Its own transmitter is 34 cm away; another rig a metre
// or more away is ~10 dB weaker. (Before 2026-12-09 it locked onto the first one it heard: with two
// rigs nearby that could be the wrong one.) Keep hands out of the rig while it boots.
#define LOCK_LISTEN_MS 2000
#define LOCK_MIN_PACKETS 20        // a transmitter must be steady (200 Hz -> ~400 in the window)
#define MAX_CANDIDATES 6
// After locking: if another of our transmitters is heard steadily (>= 50 packets in 5 s) more than
// RELOCK_DB louder than ours was at lock time, the lock was wrong (our transmitter was off, or a hand
// blocked it while choosing): choose again. A hand in the beam later only lowers ours, so it can't
// trigger this.
#define RELOCK_DB 3

typedef struct {
    uint8_t mac[6];
    uint32_t n;
    int32_t rssi_sum;
} candidate_t;

static candidate_t s_cand[MAX_CANDIDATES];
static int s_ncand;
static int64_t s_listen_until;     // 0: the window starts at the next packet
static uint8_t s_tx_mac[6];
static volatile bool s_locked, s_relock_req;
static volatile int s_tx_rssi, s_others, s_other_rssi, s_other_rssi_now, s_relocks;
static volatile uint32_t s_rx_count, s_other_count;
static volatile int32_t s_other_rssi_sum;
static volatile float s_other_pps;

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

static int cand_mean(int k)
{
    return (int)(s_cand[k].rssi_sum / (int32_t)s_cand[k].n);
}

// One of our transmitters' packets while choosing: count it, and when the window is over lock
// onto the strongest steady transmitter.
static void listen_packet(const wifi_csi_info_t *info)
{
    int64_t now = esp_timer_get_time();
    if (s_listen_until == 0) s_listen_until = now + LOCK_LISTEN_MS * 1000LL;
    int i = 0;
    while (i < s_ncand && memcmp(s_cand[i].mac, info->mac, 6) != 0) i++;
    if (i == s_ncand && s_ncand < MAX_CANDIDATES) {
        memcpy(s_cand[i].mac, info->mac, 6);
        s_cand[i].n = 0;
        s_cand[i].rssi_sum = 0;
        s_ncand++;
    }
    if (i < s_ncand) {
        s_cand[i].n++;
        s_cand[i].rssi_sum += info->rx_ctrl.rssi;
    }
    if (now < s_listen_until) return;
    int best = -1, seen = 0;
    for (int k = 0; k < s_ncand; k++) {
        if (s_cand[k].n < LOCK_MIN_PACKETS) continue;
        seen++;
        if (best < 0 || cand_mean(k) > cand_mean(best)) best = k;
    }
    if (best < 0) {                           // nothing steady yet: keep listening
        s_listen_until = now + 1000000;
        return;
    }
    int other = 0;
    for (int k = 0; k < s_ncand; k++) {
        if (k != best && s_cand[k].n >= LOCK_MIN_PACKETS && (other == 0 || cand_mean(k) > other)) other = cand_mean(k);
    }
    memcpy(s_tx_mac, s_cand[best].mac, 6);
    s_tx_rssi = cand_mean(best);
    s_others = seen - 1;
    s_other_rssi = other;
    s_locked = true;
}

static void csi_cb(void *ctx, wifi_csi_info_t *info)
{
    if (!info || !info->buf || info->payload_len > 200) return;   // our packets are ~60 bytes
    if (s_relock_req) {                       // RELOCK command: choose again
        s_locked = false;
        s_ncand = 0;
        s_listen_until = 0;
        s_relock_req = false;
    }
    const csi_tx_payload_t *pl = find_payload(info->payload, info->payload_len);
    if (!pl) return;   // not one of our transmitters' packets
    if (!s_locked) {
        listen_packet(info);
        return;
    }
    if (memcmp(info->mac, s_tx_mac, 6) != 0) {   // another rig's transmitter on this channel
        s_other_count++;
        s_other_rssi_sum += info->rx_ctrl.rssi;
        return;
    }
    uint32_t seq;
    memcpy(&seq, &pl->seq, 4);
    csi_output_push(seq, info);
    s_rx_count++;
}

void rx_relock(void)
{
    s_relock_req = true;
}

void rx_lock_info(char *buf, size_t n)
{
    if (!s_locked) {
        snprintf(buf, n, "tx=none,relocks=%d,", s_relocks);
        return;
    }
    snprintf(buf, n, "tx=" MACSTR ",tx_rssi=%d,others=%d,other_rssi=%d,other_pps=%.0f,other_rssi_now=%d,relocks=%d,",
             MAC2STR(s_tx_mac), s_tx_rssi, s_others, s_other_rssi, s_other_pps, s_other_rssi_now, s_relocks);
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
    uint32_t last = 0, last_other = 0;
    int32_t last_other_sum = 0;
    while (true) {
        vTaskDelay(pdMS_TO_TICKS(5000));
        uint32_t n = s_rx_count, o = s_other_count;
        int32_t os = s_other_rssi_sum;
        s_other_pps = (o - last_other) / 5.0f;          // other rigs' packets over the last 5 s
        s_other_rssi_now = o > last_other ? (int)((os - last_other_sum) / (int32_t)(o - last_other)) : 0;
        if (s_locked && o - last_other >= 50 && s_other_rssi_now > s_tx_rssi + RELOCK_DB) {
            ESP_LOGW(TAG_RX, "a transmitter at %d dBm is louder than ours was (%d): choosing again",
                     s_other_rssi_now, s_tx_rssi);
            s_relocks++;
            s_relock_req = true;
        }
        last_other = o;
        last_other_sum = os;
        if (!s_locked) announced = false;
        if (s_locked && !announced) {
            ESP_LOGW(TAG_RX, "locked onto transmitter " MACSTR " (RSSI %d, %d other transmitters)",
                     MAC2STR(s_tx_mac), s_tx_rssi, s_others);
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
#else
void role_rx_espnow(void) {}
#endif
