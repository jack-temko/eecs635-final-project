// On-chip gesture recognition: the PC live tool's pipeline (tools/gesture_live.py Detector +
// tools/gesture_cnn.py LiveCNN) in plain C, so the receiver decides by itself.
// No ESP-IDF calls in here: tools/chip_sim builds the same file on a PC to check it against Python.
#pragma once
#include <stdint.h>
#include <stddef.h>

#define CHIP_NSUB   114      // signal subcarriers of a 40 MHz HT-LTF
#define CHIP_NCLASS 4        // swipe, swipe_back, palm, other

typedef struct { const int8_t *q; const float *s; const float *b; int cin, cout, k, stride, pad, dil; } chip_conv_t;
typedef struct { const int8_t *q; const float *s; const float *b; int rows, cols; } chip_lin_t;
// lin: GRU forward (input, hidden), GRU reverse (input, hidden), duration branch, head; or
// without the GRU (average pool): duration branch, head.
typedef struct { int gru; int nconv; chip_conv_t conv[5]; int nlin; chip_lin_t lin[6]; } chip_net_t;

typedef struct {
    int64_t start_us, end_us;          // the movement (receiver clock)
    float probs[CHIP_NCLASS];          // mean of the nets' softmax
    int label;                         // argmax: 0 swipe, 1 swipe_back, 2 palm, 3 other
    float conf;
    int accepted;                      // a gesture (not "other") with conf >= the cutoff
    int pkts, lost;                    // packets in the movement, and missing ones (sequence gaps)
    uint32_t window_us, infer_us;      // time to build the input window / to run the nets
    int n;                             // movements classified since boot
} chip_result_t;

typedef struct {
    int armed;                         // 1: quiet, waiting for a movement; 0: inside one
    int ready;                         // the room baseline is measured (3 s of packets)
    float motion, thr, floor_;         // the detector's motion score and its threshold
    float rssi, rssi_base;
    float rate;                        // packets/s
    int drops;                         // movements dropped for running over 8 s
} chip_status_t;

typedef void *(*chip_alloc_fn)(size_t bytes);
typedef int64_t (*chip_clock_fn)(void);  // microseconds, for timing only

extern const char *const CHIP_LABELS[CHIP_NCLASS];

// Allocates the packet buffers (~3.5 MB: PSRAM on the board). 0 on success.
int chip_init(chip_alloc_fn alloc, chip_clock_fn clock);
// One CSI report of our transmitter: receiver time (us, unwrapped), the transmitter's sequence
// number, RSSI (dBm) and the 256 HT-LTF bytes of a 384-byte 40 MHz report ([imag, real] int8 per slot).
// Returns 1 when a movement ended and was classified (*out filled), else 0.
int chip_push(int64_t t_us, uint32_t seq, int rssi, const int8_t *htltf, chip_result_t *out);
// Forget the room baseline and the session statistics (new room / person).
void chip_reset(int64_t at_us);
void chip_status(chip_status_t *s);
// The 16 amplitude bands averaged over the packets since the last call (the demo's display).
void chip_bands(float *out16);
// Runs the nets on the embedded test windows. Returns 1 if they match the PC (within 1e-3).
int chip_selftest(float *max_err, float *max_err_torch, uint32_t *us_per_window);
// "nets=3,gru=1,params=...,bytes=...,model=..." for the INFO line.
void chip_model_info(char *buf, size_t n);
