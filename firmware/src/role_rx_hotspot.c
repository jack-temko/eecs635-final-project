// Receiver role: phone hotspot as the transmitter (the original setup).
//
// The board joins the hotspot, pings the gateway at PING_HZ, and records the
// CSI of every frame the hotspot sends back. Needs src/secrets.h.

#include "csi_common.h"

#if defined(CSI_ROLE_RX_HOTSPOT)

#if !__has_include("secrets.h")
#error "rx_hotspot needs firmware/src/secrets.h - copy secrets.example.h and fill in your hotspot"
#endif
#include "secrets.h"

#include <string.h>
#include "freertos/FreeRTOS.h"
#include "freertos/event_groups.h"
#include "esp_event.h"
#include "esp_log.h"
#include "esp_mac.h"
#include "esp_netif.h"
#include <inttypes.h>
#include "lwip/ip_addr.h"
#include "lwip/sockets.h"
#include "lwip/icmp.h"
#include "lwip/inet_chksum.h"

#define PING_HZ 100

static const char *TAG = "rx_hotspot";
static EventGroupHandle_t s_events;
#define GOT_IP_BIT BIT0
static uint8_t s_ap_bssid[6];
static uint32_t s_seq;

static void csi_cb(void *ctx, wifi_csi_info_t *info)
{
    if (!info || !info->buf) return;
    if (memcmp(info->mac, s_ap_bssid, 6) != 0) return;  // only frames from our AP
    csi_output_push(s_seq++, info);
}

static void wifi_event(void *arg, esp_event_base_t base, int32_t id, void *data)
{
    if (base == WIFI_EVENT && id == WIFI_EVENT_STA_DISCONNECTED) {
        wifi_event_sta_disconnected_t *d = data;
        // 201 = network not found (off / 5 GHz only), 15/204 = wrong password
        ESP_LOGW(TAG, "disconnected (reason %d), retrying", d->reason);
        xEventGroupClearBits(s_events, GOT_IP_BIT);
        esp_wifi_connect();
    } else if (base == IP_EVENT && id == IP_EVENT_STA_GOT_IP) {
        xEventGroupSetBits(s_events, GOT_IP_BIT);
    }
}

// Fire-and-forget pings on a fixed clock.
//
// ESP-IDF's esp_ping waits for each reply before scheduling the next ping, so
// when a phone hotspot answers slowly (20-70 ms in power-saving states) the rate
// collapses to 1 / reply-time (measured: 90 -> 50 -> 15 pkt/s). Here every ping
// is sent on a 100 Hz clock regardless of replies; the CSI engine measures each
// reply whenever it arrives. Replies are drained from the socket and discarded.
static void ping_task(void *arg)
{
    uint32_t gw = (uint32_t)(uintptr_t)arg;
    int s = socket(AF_INET, SOCK_RAW, IPPROTO_ICMP);
    if (s < 0) {
        ESP_LOGE(TAG, "can't open ICMP socket");
        vTaskDelete(NULL);
    }
    fcntl(s, F_SETFL, fcntl(s, F_GETFL, 0) | O_NONBLOCK);
    struct sockaddr_in to = {.sin_family = AF_INET, .sin_addr.s_addr = gw};
    struct __attribute__((packed)) {
        struct icmp_echo_hdr hdr;
        uint8_t payload[4];
    } pkt;
    uint8_t rx[96];
    uint16_t seq = 0;
    uint32_t sent = 0, send_err = 0;
    TickType_t last = xTaskGetTickCount();
    while (true) {
        memset(&pkt, 0, sizeof(pkt));
        ICMPH_TYPE_SET(&pkt.hdr, ICMP_ECHO);
        ICMPH_CODE_SET(&pkt.hdr, 0);
        pkt.hdr.id = PP_HTONS(0x4353);
        pkt.hdr.seqno = lwip_htons(seq++);
        pkt.hdr.chksum = inet_chksum(&pkt, sizeof(pkt));
        if (sendto(s, &pkt, sizeof(pkt), 0, (struct sockaddr *)&to, sizeof(to)) < 0) send_err++;
        sent++;
        while (recv(s, rx, sizeof(rx), 0) > 0) {
        }
        if (sent % (PING_HZ * 30) == 0 && send_err) {
            ESP_LOGW(TAG, "%" PRIu32 " of the last %d pings failed to send", send_err, PING_HZ * 30);
            send_err = 0;
        }
        vTaskDelayUntil(&last, pdMS_TO_TICKS(1000 / PING_HZ));
    }
}

static void ping_start(void)
{
    esp_netif_t *netif = esp_netif_get_handle_from_ifkey("WIFI_STA_DEF");
    esp_netif_ip_info_t ip;
    ESP_ERROR_CHECK(esp_netif_get_ip_info(netif, &ip));
    xTaskCreate(ping_task, "ping", 4096, (void *)(uintptr_t)ip.gw.addr, 5, NULL);
    ESP_LOGI(TAG, "pinging gateway " IPSTR " at a fixed %d Hz", IP2STR(&ip.gw), PING_HZ);
}

void role_rx_hotspot(void)
{
    s_events = xEventGroupCreate();
    wifi_base_init();
    ESP_ERROR_CHECK(esp_event_handler_register(WIFI_EVENT, ESP_EVENT_ANY_ID, wifi_event, NULL));
    ESP_ERROR_CHECK(esp_event_handler_register(IP_EVENT, IP_EVENT_STA_GOT_IP, wifi_event, NULL));

    wifi_config_t wc = {0};
    strlcpy((char *)wc.sta.ssid, WIFI_SSID, sizeof(wc.sta.ssid));
    strlcpy((char *)wc.sta.password, WIFI_PASS, sizeof(wc.sta.password));
    ESP_ERROR_CHECK(esp_wifi_set_config(WIFI_IF_STA, &wc));
    ESP_LOGI(TAG, "connecting to \"%s\"...", WIFI_SSID);
    esp_wifi_connect();
    xEventGroupWaitBits(s_events, GOT_IP_BIT, pdFALSE, pdTRUE, portMAX_DELAY);

    wifi_ap_record_t ap;
    ESP_ERROR_CHECK(esp_wifi_sta_get_ap_info(&ap));
    memcpy(s_ap_bssid, ap.bssid, 6);
    ESP_LOGI(TAG, "connected, AP " MACSTR " ch %d rssi %d", MAC2STR(ap.bssid), ap.primary, ap.rssi);

    csi_capture_start(csi_cb);
    ping_start();
    esp_log_level_set("*", ESP_LOG_WARN);   // keep driver logs out of the CSI stream
    esp_log_level_set(TAG, ESP_LOG_WARN);
}

#else
void role_rx_hotspot(void) {}
#endif
