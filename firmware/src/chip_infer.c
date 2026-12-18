// On-chip gesture pipeline, step for step the same as the PC's live tool:
//   1. per packet: amplitude of the 114 HT-LTF subcarriers, divided by their mean
//   2. motion score (std / mean over the last 0.2 s, averaged over subcarriers) against a
//      threshold re-measured every 0.5 s from the quiet part of the last 10 s; RSSI dips count too
//      (tools/gesture_live.py Detector.push)
//   3. a movement ends 0.9 s after the last active packet; 0.25-8 s long movements are classified
//   4. the window: 0.5 s before to 0.5 s after the movement, stretched to 160 steps: 16 amplitude
//      bands, motion, RSSI, 9 |change| channels with this session's running statistics
//      (tools/gesture_cnn.py window / LiveCNN.classify, cnn_transfer.net_input)
//   5. three 1D CNN + bidirectional GRU nets (int8 weights, float math), softmax averaged.
// The detector reproduces numpy's float32 arithmetic (same summation order), so it finds the same
// movements as the PC to the packet. The window math is single precision (the ESP32-S3's FPU has
// no doubles); it differs from the PC's float64 by ~1e-6.
// tools/chip_parity.py runs this file on recordings (built for the PC) and compares it with Python.
#if CHIP_INFER || !defined(ESP_PLATFORM)   // the board's rxchip build, or the PC build (tools/chip_sim)
#include "chip_infer.h"
#include "chip_model.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NSUB CHIP_NSUB
#define CAP 6000               // packet ring: 30 s at 200 Hz (the PC keeps 25 s)
#define DCAP 12000             // detector history: 60 s at 200 Hz (as the PC)
#define TV 160                 // window steps
#define NB 16                  // amplitude bands
#define NG 8                   // subcarrier groups of the |change| channels
#define NE 9                   // |change| channels: NG groups + all subcarriers
#define NX 18                  // bands, motion, RSSI
#define NIN 17                 // network input channels
#define BUFFER_S 25.0
#define HISTORY_S 10.0
#define QUIET_END 0.9
#define MIN_SEG 0.25
#define MAX_SEG 8.0
#define RSSI_DROP_DB 6.0
#define RSSI_REBASE_S 5.0
#define ROLL 20
#define PRIOR_K 10.0

#if defined(__GNUC__) && !defined(__clang__)
#define EXACT_FP __attribute__((optimize("fp-contract=off")))   // no fused multiply-add: numpy rounds each step
#else
#define EXACT_FP
#endif

const char *const CHIP_LABELS[CHIP_NCLASS] = {"swipe", "swipe_back", "palm_in", "other"};

static chip_clock_fn s_clock;
// packet ring (CAP)
static float *A;               // [CAP][NSUB] normalized amplitudes
static int64_t *T;             // receive time (us)
static double *TS;             // receive time (s)
static float *R;               // RSSI
static uint32_t *SQ;           // transmitter sequence number
static float *MP;              // the window's motion score, computed on arrival with MR[i] packets
static uint8_t *MR;
// detector history (DCAP)
static double *DTS;            // time (s)
static float *DM;              // motion (NAN while the window fills)
static float *DR;              // RSSI
// scratch
static float *SCR;             // [DCAP]
static double *HD;             // [DCAP]
static int32_t *DTI;           // [CAP] packet spacing (us)
static float *MW;              // [CAP] the window's motion of the packets in use
static float *SUB, *XD, *ED;   // [TV][NSUB], [TV][NX], [TV][NE]
static int64_t NP;             // packets so far

#define RI(i) ((int)((i) % CAP))
#define AR(i) (A + (size_t)RI(i) * NSUB)

static struct {
    int have_thr, have_rbase, armed, in_seg, blocked_on, drops, roll_c;
    double floor, thr, rssi_base, rate;
    double floor_t, rc_t, base_t, seg_start, last_active, blocked_since;
    int64_t seg_start_us, last_active_us;
    float m, rssi;
} D;

static double CS1[NE], CS2[NE];  // session statistics of the |change| channels (ChangeStats)
static int CSN, NCLS;
static float BSUM[NB];           // amplitude bands summed since the last chip_bands() (display only)
static int BN;

// ------------------------------------------------------------------ small helpers
static int roll_for(double rate)
{
    int r = (int)nearbyint(0.2 * rate);   // Python round(): half to even, as nearbyint
    return r < 5 ? 5 : r;
}

static int cmpf(const void *a, const void *b)
{
    float x = *(const float *)a, y = *(const float *)b;
    return (x > y) - (x < y);
}

static int cmpd(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static int cmpi(const void *a, const void *b)
{
    int32_t x = *(const int32_t *)a, y = *(const int32_t *)b;
    return (x > y) - (x < y);
}

static double median_f(const float *v, int n)      // v sorted
{
    if (n <= 0) return NAN;
    return n % 2 ? v[n / 2] : ((double)v[n / 2 - 1] + (double)v[n / 2]) / 2;
}

static double median_d(const double *v, int n)     // v sorted
{
    if (n <= 0) return NAN;
    return n % 2 ? v[n / 2] : (v[n / 2 - 1] + v[n / 2]) / 2;
}

static double percentile_f(const float *v, int n, double q)   // v sorted; numpy's "linear" method
{
    if (n <= 0) return NAN;
    double vi = (n - 1) * (q / 100.0), lo = floor(vi), g = vi - lo;
    int i0 = (int)lo, i1 = i0 + 1 < n ? i0 + 1 : n - 1;
    double a = v[i0], b = v[i1], d = b - a;
    return g >= 0.5 ? b - d * (1 - g) : a + d * g;
}

EXACT_FP static float np_sum(const float *a, int n)   // numpy's float32 pairwise sum, n <= 128
{
    float res = 0;
    if (n < 8) {
        for (int i = 0; i < n; i++) res += a[i];
        return res;
    }
    float r[8];
    for (int k = 0; k < 8; k++) r[k] = a[k];
    int i = 8;
    for (; i < n - (n % 8); i += 8)
        for (int k = 0; k < 8; k++) r[k] += a[i + k];
    res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
    for (; i < n; i++) res += a[i];
    return res;
}

static void groups(int n, int k, int *start)   // numpy array_split boundaries: start[0..k]
{
    int q = n / k, r = n % k;
    start[0] = 0;
    for (int g = 0; g < k; g++) start[g + 1] = start[g] + q + (g < r);
}

static int64_t lower_bound(int64_t lo, int64_t hi, double x)   // first i in [lo, hi) with t >= x
{
    while (lo < hi) {
        int64_t mid = lo + (hi - lo) / 2;
        if (TS[RI(mid)] < x) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

// Motion score of packet i over packets i-r+1..i, as numpy computes it in float32:
// (w.std(0) / (w.mean(0) + 1e-6)).mean() with w the (r, 114) normalized amplitudes.
EXACT_FP static float motion_np(int64_t i, int r)
{
    float s[NSUB], ss[NSUB], ratio[NSUB];
    memset(s, 0, sizeof(s));
    memset(ss, 0, sizeof(ss));
    for (int k = 0; k < r; k++) {
        const float *a = AR(i - r + 1 + k);
        for (int j = 0; j < NSUB; j++) s[j] += a[j];
    }
    for (int j = 0; j < NSUB; j++) s[j] = s[j] / (float)r;            // the mean
    for (int k = 0; k < r; k++) {
        const float *a = AR(i - r + 1 + k);
        for (int j = 0; j < NSUB; j++) {
            float d = a[j] - s[j];
            float d2 = d * d;
            ss[j] += d2;
        }
    }
    for (int j = 0; j < NSUB; j++) ratio[j] = sqrtf(ss[j] / (float)r) / (s[j] + 1e-6f);
    return np_sum(ratio, NSUB) / (float)NSUB;
}

// Packets/s as gesture_cnn.packet_motion measures it over packets [lo, NP): 1 / median spacing.
static double ring_rate(int64_t lo)
{
    int64_t n = NP - lo;
    if (n <= 1) return 100.0;
    for (int64_t i = lo + 1; i < NP; i++) DTI[i - lo - 1] = (int32_t)(T[RI(i)] - T[RI(i - 1)]);
    int m = (int)(n - 1);
    qsort(DTI, m, sizeof(int32_t), cmpi);
    double med = (m % 2 ? DTI[m / 2] : 0.5 * ((double)DTI[m / 2 - 1] + DTI[m / 2])) / 1e6;
    double rate = 1.0 / (med > 1e-4 ? med : 1e-4);
    double span = TS[RI(NP - 1)] - TS[RI(lo)];
    if (rate > 400 && span > 0) rate = (n - 1) / span;
    return rate;
}

// ------------------------------------------------------------------ the nets
static float BUF0[1280], BUF1[1280];

static void conv1d(const chip_conv_t *c, const float *x, int L, float *y, int *Lout)
{
    int lo = (L + 2 * c->pad - c->dil * (c->k - 1) - 1) / c->stride + 1;
    for (int o = 0; o < c->cout; o++) {
        const int8_t *wo = c->q + (size_t)o * c->cin * c->k;
        for (int t = 0; t < lo; t++) {
            int base = t * c->stride - c->pad;
            float acc = 0;
            for (int ic = 0; ic < c->cin; ic++) {
                const float *xi = x + ic * L;
                const int8_t *w = wo + ic * c->k;
                for (int j = 0; j < c->k; j++) {
                    int idx = base + j * c->dil;
                    if (idx >= 0 && idx < L) acc += w[j] * xi[idx];
                }
            }
            float v = acc * c->s[o] + c->b[o];
            y[o * lo + t] = v > 0 ? v : 0;
        }
    }
    *Lout = lo;
}

static void linear(const chip_lin_t *l, const float *x, float *y)
{
    for (int r = 0; r < l->rows; r++) {
        const int8_t *w = l->q + (size_t)r * l->cols;
        float acc = 0;
        for (int c = 0; c < l->cols; c++) acc += w[c] * x[c];
        y[r] = acc * l->s[r] + l->b[r];
    }
}

static float sigm(float v) { return 1.0f / (1.0f + expf(-v)); }

static void gru_dir(const chip_lin_t *ih, const chip_lin_t *hh, const float *z, int C, int L, int reverse, float *h)
{
    float gi[96], gh[96], x[64];
    int H = hh->cols;
    memset(h, 0, sizeof(float) * H);
    for (int step = 0; step < L; step++) {
        int t = reverse ? L - 1 - step : step;
        for (int c = 0; c < C; c++) x[c] = z[c * L + t];
        linear(ih, x, gi);
        linear(hh, h, gh);
        for (int j = 0; j < H; j++) {
            float r = sigm(gi[j] + gh[j]);
            float u = sigm(gi[H + j] + gh[H + j]);
            float n = tanhf(gi[2 * H + j] + r * gh[2 * H + j]);
            h[j] = (1 - u) * n + u * h[j];
        }
    }
}

static void net_probs(const chip_net_t *net, const float *x, float f, float *p)
{
    const float *in = x;
    float *bufs[2] = {BUF0, BUF1};
    int L = TV, C = NIN;
    for (int i = 0; i < net->nconv; i++) {
        conv1d(&net->conv[i], in, L, bufs[i % 2], &L);
        in = bufs[i % 2];
        C = net->conv[i].cout;
    }
    float h[128], logits[CHIP_NCLASS];
    int nh = 0, li = 0;
    if (net->gru) {
        gru_dir(&net->lin[0], &net->lin[1], in, C, L, 0, h);
        gru_dir(&net->lin[2], &net->lin[3], in, C, L, 1, h + net->lin[1].cols);
        nh = 2 * net->lin[1].cols;
        li = 4;
    } else {
        for (int c = 0; c < C; c++) {
            float s = 0;
            for (int t = 0; t < L; t++) s += in[c * L + t];
            h[c] = s / L;
        }
        nh = C;
    }
    linear(&net->lin[li], &f, h + nh);                   // duration branch
    for (int j = 0; j < net->lin[li].rows; j++) h[nh + j] = h[nh + j] > 0 ? h[nh + j] : 0;
    linear(&net->lin[li + 1], h, logits);
    float mx = logits[0], sum = 0;
    for (int k = 1; k < CHIP_NCLASS; k++) mx = logits[k] > mx ? logits[k] : mx;
    for (int k = 0; k < CHIP_NCLASS; k++) sum += (p[k] = expf(logits[k] - mx));
    for (int k = 0; k < CHIP_NCLASS; k++) p[k] /= sum;
}

static void ensemble(const float *x, float f, float *p)
{
    float q[CHIP_NCLASS];
    for (int k = 0; k < CHIP_NCLASS; k++) p[k] = 0;
    for (int n = 0; n < CHIP_NNETS; n++) {
        net_probs(&CHIP_NETS[n], x, f, q);
        for (int k = 0; k < CHIP_NCLASS; k++) p[k] += q[k];
    }
    for (int k = 0; k < CHIP_NCLASS; k++) p[k] /= CHIP_NNETS;
}

// ------------------------------------------------------------------ the window (LiveCNN.classify)
// The window's motion score of packets [from, to] for a snapshot starting at lo, with r packets
// per score (gesture_cnn.packet_motion: NAN for the snapshot's first r-1 packets).
static void window_motion(int64_t lo, int64_t from, int64_t to, int r)
{
    for (int64_t i = from; i <= to; i++) {
        int k = RI(i);
        if (i - lo < r - 1) MW[k] = NAN;
        else if (MR[k] == r) MW[k] = MP[k];
        else MW[k] = motion_np(i, r);                    // the rate changed since: compute it now
    }
}

static float WIN[TV * (NX + NE)], XIN[NIN * TV];

static int classify(int64_t start_us, int64_t end_us, double s0, double e0, chip_result_t *out)
{
    int64_t c0 = s_clock ? s_clock() : 0;
    int64_t lo_cap = NP > CAP ? NP - CAP : 0;
    double now = TS[RI(NP - 1)];
    int64_t lo = lower_bound(lo_cap, NP, now - BUFFER_S);      // the PC keeps the last 25 s
    double rate = ring_rate(lo);
    int r = rate > 120 ? roll_for(rate) : ROLL;
    double a = s0 - 0.5, b = fmin(fmax(e0 + 0.5, a + 1.5), a + 8.0);
    int64_t i_hist = lower_bound(lo, NP, s0 - HISTORY_S);
    int64_t i_a = lower_bound(lo, NP, a);
    if (i_a > lo) i_a--;
    int64_t i_b = lower_bound(lo, NP, b);
    if (i_b >= NP) i_b = NP - 1;
    int64_t m_lo = i_hist < i_a ? i_hist : i_a;
    window_motion(lo, m_lo, i_b, r);

    // quiet history before the movement: motion floor and RSSI baseline
    int nh = 0;
    for (int64_t i = i_hist; i < NP && TS[RI(i)] < s0; i++)
        if (isfinite(MW[RI(i)])) { SCR[nh] = MW[RI(i)]; HD[nh++] = R[RI(i)]; }
    if (nh < 20) {                                             // session just started
        m_lo = lo;
        window_motion(lo, lo, i_b, r);
        double lim = fmax(s0, TS[RI(lo)] + 1.0);
        nh = 0;
        for (int64_t i = lo; i < NP && TS[RI(i)] < lim; i++)
            if (isfinite(MW[RI(i)])) { SCR[nh] = MW[RI(i)]; HD[nh++] = R[RI(i)]; }
    }
    double floor_, rmed;
    if (nh > 0) {
        qsort(SCR, nh, sizeof(float), cmpf);
        floor_ = percentile_f(SCR, nh, 30);
        qsort(HD, nh, sizeof(double), cmpd);
        rmed = median_d(HD, nh);
    } else {
        int k = 0;
        for (int64_t i = m_lo; i <= i_b; i++) if (isfinite(MW[RI(i)])) SCR[k++] = MW[RI(i)];
        qsort(SCR, k, sizeof(float), cmpf);
        floor_ = median_f(SCR, k);
        k = 0;
        for (int64_t i = lo; i < NP; i++) HD[k++] = R[RI(i)];
        qsort(HD, k, sizeof(double), cmpd);
        rmed = median_d(HD, k);
    }

    // 160 steps from a to b, linear interpolation between packets
    int gb[NB + 1], ge[NG + 1];
    groups(NSUB, NB, gb);
    groups(NSUB, NG, ge);
    double step = (b - a) / (TV - 1);
    float fl = (float)floor_, inv_fl = (float)(1.0 / (floor_ + 1e-6)), rm = (float)rmed;
    for (int k = 0; k < TV; k++) {
        double q = k == TV - 1 ? b : k * step + a;
        int64_t i = lower_bound(lo, NP, q);
        if (i < lo + 1) i = lo + 1;
        if (i > NP - 1) i = NP - 1;
        double t0 = TS[RI(i - 1)], t1 = TS[RI(i)];
        double wd = (q - t0) / fmax(t1 - t0, 1e-9);
        float w = (float)(wd < 0 ? 0 : wd > 1 ? 1 : wd), w0 = 1 - w;
        const float *a0 = AR(i - 1), *a1 = AR(i);
        float *sub = SUB + (size_t)k * NSUB;
        for (int s = 0; s < NSUB; s++) sub[s] = a0[s] * w0 + a1[s] * w;
        float *x = XD + k * NX;
        for (int g = 0; g < NB; g++) {
            float acc = 0;
            for (int s = gb[g]; s < gb[g + 1]; s++) acc += sub[s];
            x[g] = acc / (gb[g + 1] - gb[g]);
        }
        float m0 = MW[RI(i - 1)], m1 = MW[RI(i)];
        if (!isfinite(m0)) m0 = fl;
        if (!isfinite(m1)) m1 = fl;
        x[NB] = (m0 * w0 + m1 * w) * inv_fl;
        x[NB + 1] = R[RI(i - 1)] * w0 + R[RI(i)] * w - rm;
        for (int c = 0; c < NX; c++) x[c] = (x[c] - CHIP_FIXED_MU[c]) / CHIP_FIXED_SD[c];
    }
    int k0 = TV / 20 > 3 ? TV / 20 : 3;                      // the first 8 steps: the window's start
    for (int c = 0; c < NB; c++) {
        float m = 0;
        for (int k = 0; k < k0; k++) m += XD[k * NX + c];
        m /= k0;
        for (int k = 0; k < TV; k++) XD[k * NX + c] -= m;
    }
    static float base[NSUB];
    for (int s = 0; s < NSUB; s++) {
        float m = 0;
        for (int k = 0; k < k0; k++) m += SUB[(size_t)k * NSUB + s];
        base[s] = m / k0;
    }
    for (int k = 0; k < TV; k++) {
        const float *sub = SUB + (size_t)k * NSUB;
        float all = 0, *e = ED + k * NE;
        for (int g = 0; g < NG; g++) {
            float acc = 0;
            for (int s = ge[g]; s < ge[g + 1]; s++) acc += fabsf(sub[s] - base[s]);
            e[g] = acc / (ge[g + 1] - ge[g]);
            all += acc;
        }
        e[NG] = all / NSUB;
    }

    // |change| channels against this session's statistics, then update them (ChangeStats)
    float mu[NE], sd[NE];
    for (int j = 0; j < NE; j++) {
        double m = (CS1[j] + PRIOR_K * CHIP_PRIOR_MU[j]) / (CSN + PRIOR_K);
        double ex = (CS2[j] + PRIOR_K * CHIP_PRIOR_EX2[j]) / (CSN + PRIOR_K);
        mu[j] = (float)m;
        sd[j] = (float)sqrt(fmax(ex - m * m, 1e-8));
    }
    for (int j = 0; j < NE; j++) {
        float s1 = 0, s2 = 0;
        for (int k = 0; k < TV; k++) {
            float v = ED[k * NE + j];
            s1 += v;
            s2 += v * v;
        }
        CS1[j] += s1 / TV;
        CS2[j] += s2 / TV;
    }
    CSN++;
    for (int k = 0; k < TV; k++) {
        float *w = WIN + k * (NX + NE);
        for (int c = 0; c < NX; c++) w[c] = XD[k * NX + c];
        for (int j = 0; j < NE; j++) w[NX + j] = (ED[k * NE + j] - mu[j]) / sd[j];
    }

    // network input (cnn_transfer.net_input): 4 band averages, motion, RSSI, 9 |change|, then
    // RSSI and motion rescaled to the window's own range
    for (int k = 0; k < TV; k++) {
        const float *w = WIN + k * (NX + NE);
        for (int g = 0; g < 4; g++) XIN[g * TV + k] = (((w[4 * g] + w[4 * g + 1]) + w[4 * g + 2]) + w[4 * g + 3]) / 4.0f;
        for (int c = 0; c < NX + NE - NB; c++) XIN[(4 + c) * TV + k] = w[NB + c];
    }
    for (int j = 0; j < 2; j++) {
        int src = j == 0 ? NB + 1 : NB, dst = 15 + j;
        float mn = WIN[src], mx = WIN[src];
        for (int k = 1; k < TV; k++) {
            float v = WIN[k * (NX + NE) + src];
            mn = v < mn ? v : mn;
            mx = v > mx ? v : mx;
        }
        for (int k = 0; k < TV; k++) XIN[dst * TV + k] = (WIN[k * (NX + NE) + src] - mn) / (mx - mn + 1e-3f) * 2 - 1;
    }
    float f = ((float)(e0 - s0) - CHIP_FMU) / CHIP_FSD;
    int64_t c1 = s_clock ? s_clock() : 0;
    ensemble(XIN, f, out->probs);
    int64_t c2 = s_clock ? s_clock() : 0;

    int best = 0;
    for (int k = 1; k < CHIP_NCLASS; k++) if (out->probs[k] > out->probs[best]) best = k;
    out->start_us = start_us;
    out->end_us = end_us;
    out->label = best;
    out->conf = out->probs[best];
    out->accepted = best != 3 && out->conf >= CHIP_MIN_CONF;
    int cnt = 0;
    uint32_t q0 = 0, q1 = 0;
    for (int64_t i = lower_bound(lo, NP, s0); i < NP && TS[RI(i)] <= e0; i++) {
        if (cnt++ == 0) q0 = SQ[RI(i)];
        q1 = SQ[RI(i)];
    }
    out->pkts = cnt;
    out->lost = cnt ? (int)(q1 - q0 + 1) - cnt : 0;
    out->window_us = (uint32_t)(c1 - c0);
    out->infer_us = (uint32_t)(c2 - c1);
    out->n = ++NCLS;
    return 1;
}

// ------------------------------------------------------------------ the detector (Detector.push)
static void update_floor(double now)
{
    if (now - D.floor_t < 0.5 || !D.armed) return;
    D.floor_t = now;
    int n = NP < DCAP ? (int)NP : DCAP, k0 = (int)((NP - n) % DCAP);
    int cnt = 0, nq = 0, nr = 0;
    double first = 0, t10 = now - 10;
    for (int j = 0, k = k0; j < n; j++, k = k + 1 == DCAP ? 0 : k + 1) {
        double t = DTS[k];
        if (t < D.base_t) continue;
        if (isfinite(DM[k])) {
            if (cnt++ == 0) first = t;
            if (t >= t10) SCR[nq++] = DM[k];
        }
        if (t >= t10) HD[nr++] = DR[k];
    }
    if (cnt < 50 || first > now - 3) return;
    qsort(SCR, nq, sizeof(float), cmpf);
    double lim = percentile_f(SCR, nq, 30) * 3;
    int nk = 0;
    while (nk < nq && SCR[nk] <= lim) nk++;                  // sorted: the kept values are a prefix
    double fl = median_f(SCR, nk);
    if (fl > 0) {
        double *dev = HD + nr;                               // after the RSSI values
        for (int j = 0; j < nk; j++) dev[j] = fabs(SCR[j] - fl);
        qsort(dev, nk, sizeof(double), cmpd);
        D.floor = fl;
        D.thr = fmax(fl + 4 * median_d(dev, nk), 1.4 * fl);
        D.have_thr = 1;
        D.rate = cnt / fmax(DTS[(NP - 1) % DCAP] - first, 1e-3);
    }
    qsort(HD, nr, sizeof(double), cmpd);
    D.rssi_base = median_d(HD, nr);
    D.have_rbase = 1;
}

int chip_push(int64_t t_us, uint32_t seq, int rssi, const int8_t *h, chip_result_t *out)
{
    // 1. amplitudes: slots -58..-2 then 2..58 of the 128-slot HT-LTF, pairs [imag, real]
    float amp[NSUB];
    int k = 0;
    for (int s = 128 - 58; s <= 128 - 2; s++) amp[k++] = sqrtf((float)(h[2 * s] * h[2 * s] + h[2 * s + 1] * h[2 * s + 1]));
    for (int s = 2; s <= 58; s++) amp[k++] = sqrtf((float)(h[2 * s] * h[2 * s] + h[2 * s + 1] * h[2 * s + 1]));
    float den = np_sum(amp, NSUB) / (float)NSUB + 1e-6f;
    double now = (double)t_us / 1e6;
    int ri = RI(NP), di = (int)(NP % DCAP);
    float *dst = A + (size_t)ri * NSUB;
    for (int s = 0; s < NSUB; s++) dst[s] = amp[s] / den;
    for (int g = 0, s = 0; g < NB; g++) {                  // display: 16 bands (sizes 8, 8, then 7s)
        int n = NSUB / NB + (g < NSUB % NB);
        for (int e = s + n; s < e; s++) BSUM[g] += dst[s] / n;
    }
    BN++;
    T[ri] = t_us;
    TS[ri] = now;
    R[ri] = (float)rssi;
    SQ[ri] = seq;
    DTS[di] = now;
    DR[di] = (float)rssi;
    NP++;
    D.rssi = (float)rssi;

    // 2. motion over the last 0.2 s: the detector's (packets/s from its floor update) and the
    //    window's (packets/s from the median spacing, re-measured every 0.5 s)
    if (now - D.rc_t >= 0.5) {
        D.rc_t = now;
        double rate = ring_rate(lower_bound(NP > CAP ? NP - CAP : 0, NP, now - BUFFER_S));
        D.roll_c = rate > 120 ? roll_for(rate) : ROLL;
    }
    int roll = D.rate > 120 ? roll_for(D.rate) : ROLL;
    float m = NP < roll ? NAN : motion_np(NP - 1, roll);
    MR[ri] = 0;
    if (D.roll_c > 0 && NP >= D.roll_c) {
        MP[ri] = D.roll_c == roll ? m : motion_np(NP - 1, D.roll_c);
        MR[ri] = (uint8_t)D.roll_c;
    }
    DM[di] = m;
    D.m = m;
    if (isnan(m)) return 0;
    update_floor(now);
    if (!D.have_thr) return 0;

    // 3. movement start / end
    int blocked = D.have_rbase && rssi < D.rssi_base - RSSI_DROP_DB;
    if (blocked && m <= D.thr) {                               // RSSI low with no motion for 5 s:
        if (!D.blocked_on) {                                   // the room changed, take the new level
            D.blocked_since = now;
            D.blocked_on = 1;
        } else if (now - D.blocked_since > RSSI_REBASE_S) {
            int n = NP < DCAP ? (int)NP : DCAP, nr = 0;
            for (int j = 0, kk = (int)((NP - n) % DCAP); j < n; j++, kk = kk + 1 == DCAP ? 0 : kk + 1)
                if (DTS[kk] >= now - 1.0) HD[nr++] = DR[kk];
            qsort(HD, nr, sizeof(double), cmpd);
            D.rssi_base = median_d(HD, nr);
            D.blocked_on = 0;
            blocked = 0;
        }
    } else {
        D.blocked_on = 0;
    }
    if (m > D.thr || blocked) {
        if (!D.in_seg) {
            D.seg_start = now;
            D.seg_start_us = t_us;
            D.in_seg = 1;
            D.armed = 0;
        }
        D.last_active = now;
        D.last_active_us = t_us;
        if (now - D.seg_start > MAX_SEG) {                     // someone walking around: drop it
            D.drops++;
            D.in_seg = 0;
            D.armed = 1;
        }
        return 0;
    }
    if (D.in_seg && now - D.last_active >= QUIET_END) {
        D.in_seg = 0;
        D.armed = 1;
        if (D.last_active - D.seg_start >= MIN_SEG)
            return classify(D.seg_start_us, D.last_active_us, D.seg_start, D.last_active, out);
    }
    return 0;
}

// ------------------------------------------------------------------ setup, status, self-test
int chip_init(chip_alloc_fn alloc, chip_clock_fn clock)
{
    s_clock = clock;
    A = alloc(sizeof(float) * CAP * NSUB);
    T = alloc(sizeof(int64_t) * CAP);
    TS = alloc(sizeof(double) * CAP);
    R = alloc(sizeof(float) * CAP);
    SQ = alloc(sizeof(uint32_t) * CAP);
    MP = alloc(sizeof(float) * CAP);
    MR = alloc(CAP);
    DTS = alloc(sizeof(double) * DCAP);
    DM = alloc(sizeof(float) * DCAP);
    DR = alloc(sizeof(float) * DCAP);
    SCR = alloc(sizeof(float) * DCAP);
    HD = alloc(sizeof(double) * DCAP * 2);
    DTI = alloc(sizeof(int32_t) * CAP);
    MW = alloc(sizeof(float) * CAP);
    SUB = alloc(sizeof(float) * TV * NSUB);
    XD = alloc(sizeof(float) * TV * NX);
    ED = alloc(sizeof(float) * TV * NE);
    if (!A || !T || !TS || !R || !SQ || !MP || !MR || !DTS || !DM || !DR || !SCR || !HD || !DTI || !MW || !SUB ||
        !XD || !ED)
        return -1;
    memset(MR, 0, CAP);
    memset(&D, 0, sizeof(D));
    D.rate = 80.0;
    D.armed = 1;
    NP = 0;
    return 0;
}

void chip_reset(int64_t at_us)
{
    D.have_thr = D.have_rbase = D.in_seg = 0;
    D.armed = 1;
    D.base_t = (double)at_us / 1e6;
    D.floor_t = 0;
    memset(CS1, 0, sizeof(CS1));
    memset(CS2, 0, sizeof(CS2));
    CSN = 0;
}

void chip_status(chip_status_t *s)
{
    s->armed = D.armed;
    s->ready = D.have_thr;
    s->motion = D.m;
    s->thr = (float)D.thr;
    s->floor_ = (float)D.floor;
    s->rssi = D.rssi;
    s->rssi_base = (float)D.rssi_base;
    s->rate = (float)D.rate;
    s->drops = D.drops;
}

void chip_bands(float *out)
{
    for (int g = 0; g < NB; g++) out[g] = BN ? BSUM[g] / BN : 0;
    memset(BSUM, 0, sizeof(BSUM));
    BN = 0;
}

int chip_selftest(float *max_err, float *max_err_torch, uint32_t *us_per_window)
{
    float p[CHIP_NCLASS], e = 0, et = 0;
    int64_t c0 = s_clock ? s_clock() : 0;
    for (int i = 0; i < CHIP_TEST_N; i++) {
        ensemble(CHIP_TEST_X + (size_t)i * NIN * TV, CHIP_TEST_F[i], p);
        for (int k = 0; k < CHIP_NCLASS; k++) {
            float d = fabsf(p[k] - CHIP_TEST_P[i * CHIP_NCLASS + k]), dt = fabsf(p[k] - CHIP_TEST_PT[i * CHIP_NCLASS + k]);
            e = d > e ? d : e;
            et = dt > et ? dt : et;
        }
    }
    int64_t c1 = s_clock ? s_clock() : 0;
    *max_err = e;
    *max_err_torch = et;
    *us_per_window = (uint32_t)((c1 - c0) / CHIP_TEST_N);
    return e < 1e-3f && et < 2e-2f;
}

void chip_model_info(char *buf, size_t n)
{
    snprintf(buf, n, "chip=1,chip_nets=%d,chip_net=%s,chip_weights=%d,chip_kb=%.1f,chip_min_conf=%.2f,chip_model=%s,",
             CHIP_NNETS, CHIP_GRU ? "cnn+bigru" : "cnn+avgpool", CHIP_PARAMS_PER_NET * CHIP_NNETS,
             CHIP_MODEL_BYTES / 1024.0, (double)CHIP_MIN_CONF, CHIP_MODEL_NAME);
}

#endif  // CHIP_INFER || !ESP_PLATFORM
