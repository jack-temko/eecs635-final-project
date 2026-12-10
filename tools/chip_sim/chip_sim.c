// The receiver's gesture pipeline (firmware/src/chip_infer.c) on a PC, for tools/chip_parity.py
// and tools/chip_demo.py --replay.
//   chip_sim <packets.bin>   one line per classified movement:
//       G,<start_us>,<end_us>,<label>,<conf>,<accepted>,<p_swipe>,<p_swipe_back>,<p_palm>,<p_other>,<pkts>,<lost>
//   chip_sim --demo <packets.bin>   the board's serial lines (GESTURE, CHIP every 50 ms), each after
//                            its packet time in us: "<t_us> <line>"
//   chip_sim --selftest      the firmware's SELFTEST
// packets.bin: per packet int64 t_us, uint32 seq, int32 rssi, int8 htltf[256] (little-endian).
#include "chip_infer.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static int64_t clk(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t)ts.tv_sec * 1000000 + ts.tv_nsec / 1000;
}

int main(int argc, char **argv)
{
    if (chip_init(malloc, clk) != 0) {
        fprintf(stderr, "chip_init failed\n");
        return 1;
    }
    if (argc > 1 && strcmp(argv[1], "--selftest") == 0) {
        float e, et;
        uint32_t us;
        int ok = chip_selftest(&e, &et, &us);
        char info[256];
        chip_model_info(info, sizeof(info));
        printf("SELFTEST,%s,%.3g,%.3g,%u\n%s\n", ok ? "pass" : "FAIL", e, et, us, info);
        return ok ? 0 : 2;
    }
    int demo = argc > 2 && strcmp(argv[1], "--demo") == 0;
    if (argc < 2) {
        fprintf(stderr, "usage: chip_sim packets.bin | --demo packets.bin | --selftest\n");
        return 1;
    }
    const char *fn = argv[demo ? 2 : 1];
    FILE *f = fopen(fn, "rb");
    if (!f) {
        perror(fn);
        return 1;
    }
    int64_t t, next_status = 0, win_t0 = -1;
    uint32_t seq, last_seq = 0;
    int32_t rssi;
    int8_t h[256];
    chip_result_t r;
    long n = 0, win_pk = 0, win_lost = 0;
    uint64_t win_us = 0, inf_us = 0;
    while (fread(&t, 8, 1, f) == 1 && fread(&seq, 4, 1, f) == 1 && fread(&rssi, 4, 1, f) == 1 && fread(h, 1, 256, f) == 256) {
        if (n++ && seq - last_seq > 1 && seq - last_seq < 2000) win_lost += seq - last_seq - 1;
        last_seq = seq;
        win_pk++;
        int got = chip_push(t, seq, rssi, h, &r);
        if (got) {
            win_us += r.window_us;
            inf_us += r.infer_us;
        }
        if (!demo) {
            if (got)
                printf("G,%lld,%lld,%s,%.6f,%d,%.6f,%.6f,%.6f,%.6f,%d,%d\n", (long long)r.start_us, (long long)r.end_us,
                       CHIP_LABELS[r.label], r.conf, r.accepted, r.probs[0], r.probs[1], r.probs[2], r.probs[3], r.pkts,
                       r.lost);
            continue;
        }
        if (got)
            printf("%lld GESTURE,%d,%s,%.3f,%d,%.3f,%.3f,%.3f,%.3f,%d,%d,%d,%u,%u,0\n", (long long)t, r.n,
                   CHIP_LABELS[r.label], r.conf, r.accepted, r.probs[0], r.probs[1], r.probs[2], r.probs[3],
                   (int)((r.end_us - r.start_us) / 1000), r.pkts, r.lost, r.window_us, r.infer_us);
        if (win_t0 < 0) win_t0 = t;
        if (t >= next_status) {
            chip_status_t st;
            float b[16];
            chip_status(&st);
            chip_bands(b);
            double span = (t - win_t0) / 1e6 > 0.05 ? (t - win_t0) / 1e6 : 0.05;
            printf("%lld CHIP,%s,%.4f,%.4f,%d,%.1f,%.0f,%.0f,0,-1", (long long)t,
                   !st.ready ? "wait" : st.armed ? "armed" : "move", st.motion, st.thr, (int)st.rssi, st.rssi_base,
                   win_pk / span, win_lost / span);
            for (int k = 0; k < 16; k++) printf(",%.3f", b[k]);
            printf("\n");
            next_status = t + 50000;
            if (span > 1.0) {
                win_pk = win_lost = 0;
                win_t0 = t;
            }
        }
    }
    chip_status_t s;
    chip_status(&s);
    printf("END,%ld,%d,%llu,%llu\n", n, s.drops, (unsigned long long)win_us, (unsigned long long)inf_us);
    return 0;
}
