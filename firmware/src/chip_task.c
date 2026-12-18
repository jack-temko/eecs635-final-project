// The receiver's on-chip gesture recognition (build env "rxchip"): feeds every CSI report of our
// transmitter to chip_infer.c on core 1 and prints what it decides.
//
// Lines it prints (text, between the binary CSI frames if RAW is on):
//   GESTURE,<n>,<label>,<conf>,<accepted>,<p_swipe>,<p_swipe_back>,<p_palm>,<p_other>,<dur_ms>,
//           <pkts>,<lost>,<window_us>,<infer_us>,<queue_max>
//       one per movement the detector ended; label swipe / swipe_back / palm_in / other;
//       accepted = 1 when it is a gesture with conf >= CHIP_MIN_CONF (the LED blinks then)
//   CHIP,<state>,<motion>,<thr>,<rssi>,<rssi_base>,<pps>,<lost_pps>,<qdrops>,<cpu_pct>,<b0>..<b15>
//       20 times a second: detector state (wait = measuring the room, armed, move), its motion
//       score and threshold, RSSI and its baseline, packets/s, missing packets/s, packets the
//       inference task could not take, its CPU share on core 1 (%), and the 16 amplitude bands
//       averaged since the last CHIP line (for the demo's display only: the decisions are made here)
//   SELFTEST,<pass|FAIL>,<max_err>,<max_err_vs_pytorch>,<us_per_window>
//   CHIP_RESET_OK / CHIP_ERROR,<why>
// Commands (csi_common.c cmd_task): SELFTEST, CHIPRESET, RAW 0|1, LED 0|1.
#if CHIP_INFER
#include "chip_task.h"
#include "chip_infer.h"
#include "csi_common.h"

#include <inttypes.h>
#include <stdio.h>
#include <string.h>

#include "esp_heap_caps.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/queue.h"
#include "freertos/task.h"

#define CHIP_QDEPTH 160          // 0.8 s of packets: a classification (~0.1-0.3 s) never loses any
#define STATUS_US 50000          // CHIP line every 50 ms

typedef struct {
    int64_t t_us;
    uint32_t seq;
    int8_t rssi;
    int8_t h[256];               // the 40 MHz HT-LTF: 128 slots of [imag, real]
} chip_pkt_t;

static QueueHandle_t s_q;
static volatile uint32_t s_qdrops;
static volatile int s_selftest_req, s_reset_req;
static volatile int s_led = 1;
static int s_ok;
static uint32_t s_last_ts;
static int64_t s_t, s_last_cpu = -1;

static void *psram_alloc(size_t n)
{
    void *p = heap_caps_malloc(n, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    if (p) memset(p, 0, n);
    return p;
}

static int64_t clock_us(void) { return esp_timer_get_time(); }

void chip_feed(uint32_t seq, const wifi_csi_info_t *info)
{
    if (!s_ok || info->len != 384) return;     // 40 MHz HT-LTF reports only (the trained format)
    // Time: the steps of the packet's 32-bit microsecond timestamp (wraps every 71.6 min). A step
    // that is negative or over 2 s is a corrupt timestamp (single packets ~1000 s off, seen in
    // recordings): take that step from the CPU timer instead.
    uint32_t ts = info->rx_ctrl.timestamp;
    int64_t cpu = esp_timer_get_time();
    if (s_last_cpu < 0) {
        s_t = ts;
    } else {
        int64_t dt = (int32_t)(ts - s_last_ts);
        if (dt <= 0 || dt > 2000000) dt = cpu - s_last_cpu > 1 ? cpu - s_last_cpu : 1;
        s_t += dt;
    }
    s_last_ts = ts;
    s_last_cpu = cpu;
    chip_pkt_t p;
    p.t_us = s_t;
    p.seq = seq;
    p.rssi = info->rx_ctrl.rssi;
    memcpy(p.h, info->buf + 128, 256);
    if (xQueueSend(s_q, &p, 0) != pdTRUE) s_qdrops++;
}

void chip_request_selftest(void) { s_selftest_req = 1; }
void chip_request_reset(void) { s_reset_req = 1; }
void chip_set_led(int on) { s_led = on; }

static void selftest(void)
{
    float e, et;
    uint32_t us;
    int ok = chip_selftest(&e, &et, &us);
    printf("SELFTEST,%s,%.2e,%.2e,%" PRIu32 "\n", ok ? "pass" : "FAIL", e, et, us);
    fflush(stdout);
}

static void infer_task(void *arg)
{
    chip_pkt_t p = {0};
    chip_result_t r;
    chip_status_t st;
    int64_t next_status = 0, busy = 0, busy_t0 = clock_us();
    int qmax = 0, pkts = 0, lost = 0;
    uint32_t last_seq = 0;
    float bands[16];
    selftest();                                // once at boot, so a log shows the model works
    while (true) {
        if (xQueueReceive(s_q, &p, pdMS_TO_TICKS(100)) == pdTRUE) {
            int64_t c0 = clock_us();
            int waiting = (int)uxQueueMessagesWaiting(s_q);
            qmax = waiting > qmax ? waiting : qmax;
            if (pkts++ && p.seq - last_seq > 1 && p.seq - last_seq < 2000) lost += (int)(p.seq - last_seq - 1);
            last_seq = p.seq;
            if (chip_push(p.t_us, p.seq, p.rssi, p.h, &r)) {
                printf("GESTURE,%d,%s,%.3f,%d,%.3f,%.3f,%.3f,%.3f,%d,%d,%d,%" PRIu32 ",%" PRIu32 ",%d\n", r.n,
                       CHIP_LABELS[r.label], r.conf, r.accepted, r.probs[0], r.probs[1], r.probs[2], r.probs[3],
                       (int)((r.end_us - r.start_us) / 1000), r.pkts, r.lost, r.window_us, r.infer_us, qmax);
                fflush(stdout);
                qmax = 0;
                if (r.accepted && s_led) {     // the PC tool's patterns: swipe 1 short, back 2 short, palm long
                    if (r.label == 0) led_blink(1, 150);
                    else if (r.label == 1) led_blink(2, 150);
                    else led_blink(1, 1000);
                }
            }
            busy += clock_us() - c0;
        }
        if (s_selftest_req) {
            s_selftest_req = 0;
            selftest();
        }
        if (s_reset_req) {
            s_reset_req = 0;
            chip_reset(p.t_us);
            printf("CHIP_RESET_OK\n");
            fflush(stdout);
        }
        int64_t now = clock_us();
        if (now >= next_status) {
            double span = (now - busy_t0) / 1e6;
            chip_status(&st);
            chip_bands(bands);
            printf("CHIP,%s,%.4f,%.4f,%d,%.1f,%.0f,%.0f,%" PRIu32 ",%.0f,"
                   "%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f\n",
                   !st.ready ? "wait" : st.armed ? "armed" : "move", st.motion, st.thr, (int)st.rssi,
                   st.rssi_base, pkts / span, lost / span, s_qdrops, 100.0 * busy / (now - busy_t0),
                   bands[0], bands[1], bands[2], bands[3], bands[4], bands[5], bands[6], bands[7], bands[8],
                   bands[9], bands[10], bands[11], bands[12], bands[13], bands[14], bands[15]);
            fflush(stdout);
            next_status = now + STATUS_US;
            if (span > 1.0) {                  // rates over the last ~1 s
                busy = pkts = lost = 0;
                busy_t0 = now;
            }
        }
    }
}

void chip_task_start(void)
{
    if (chip_init(psram_alloc, clock_us) != 0) {
        printf("CHIP_ERROR,no PSRAM: on-chip gestures off (needs a board with PSRAM, build env rxchip)\n");
        fflush(stdout);
        return;
    }
    s_q = xQueueCreate(CHIP_QDEPTH, sizeof(chip_pkt_t));
    if (!s_q) {
        printf("CHIP_ERROR,no memory for the packet queue\n");
        fflush(stdout);
        return;
    }
    s_ok = 1;
    xTaskCreatePinnedToCore(infer_task, "chip_infer", 8192, NULL, 4, NULL, 1);
}

int chip_ready(void) { return s_ok; }

#endif  // CHIP_INFER
