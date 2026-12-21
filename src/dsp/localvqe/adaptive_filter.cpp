// LocalVQE v1.4-AEC 2.7K adaptive echo filter. See SOURCE.md and LICENSE-Apache.
// Copyright the LocalVQE contributors.
// Adapted for NoiseTrim with a C interface.
#include "weights.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <memory>
#include <vector>

#if defined(NOISETRIM_LOCALVQE_AVX2)
// Enable AVX2 only for this kernel's functions. Applying -mavx2 to the
// whole file can also specialize shared C++ library template functions.
#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("avx2"))), apply_to=function)
#else
#pragma GCC push_options
#pragma GCC target("avx2")
#endif
#define noisetrim_localvqe_create noisetrim_localvqe_avx2_create
#define noisetrim_localvqe_destroy noisetrim_localvqe_avx2_destroy
#define noisetrim_localvqe_reset noisetrim_localvqe_avx2_reset
#define noisetrim_localvqe_process noisetrim_localvqe_avx2_process
#endif

namespace {

struct daf_frontend {
    // ---- filter constants ----
    static constexpr int M = 128;          // 2.67 ms at 48 kHz
    static constexpr int N = 128;          // partitions (341 ms at 48 kHz)
    static constexpr int NFFT = 256;
    static constexpr int NB = 129;         // bins
    static constexpr int K_ITER = 2;       // data-reuse updates per block
    static constexpr float A_DECAY = 0.999f;
    static constexpr float P_INIT = 1e3f;

    // ---- GCC constants ----
    static constexpr int G_WIN = 16384;
    static constexpr int G_HOP = 8000;
    static constexpr int G_NFFT = 32768;
    static constexpr int G_MAXLAG = 16384;
    static constexpr float G_GATE_DB = 26.0f;
    static constexpr float G_CONF_THR = 8.0f;

    // filter state
    std::vector<float> Hr, Hi;             // (N, NB)
    std::vector<float> Xr_r, Xr_i;         // (N, NB) ring
    size_t spectrum_head = 0;
    size_t reference_partition(int age) const {
        return ((spectrum_head + age) % N) * NB;
    }
    std::vector<float> P;                  // (N, NB)
    std::vector<float> x_old;              // (M)
    int p_idx = 0;

    // controller weights and state
    ControllerWeights weights;
    std::vector<float> hg;                 // (8)
    std::vector<float> hb;                 // (NB, 16)
    std::vector<float> hp;                 // (N, 8)

    // GCC state
    std::vector<float> gcc_Sr, gcc_Si;     // (G_NFFT/2+1)
    std::vector<float> mic_ring, ref_ring; // G_WIN history for windows
    size_t gcc_head = 0;                  // oldest sample, also the next write
    long long n_seen = 0;
    float gcc_maxrms = 1e-12f;
    int gcc_best = 0;                      // peak of the accumulated GCC spectrum
    float gcc_conf = 0.0f;                 // confidence of that peak
    int cur_shift = 0;                     // applied ref delay (samples)
    int earlier_lag = -1;                  // previous credible earlier peak
    bool gcc_locked = false;               // shift locked after first confident
                                           // estimate past LOCK_AFTER (stable
                                           // ref stream; re-shifts force filter
                                           // re-convergence)
    static constexpr long long LOCK_AFTER = 56000;  // 1.17 s at 48 kHz

    // ref delay line for shift application
    std::vector<float> ref_dline;          // G_MAXLAG + M
    size_t ref_dpos = 0;
};

// The filter runs several transforms per block. Cache bit reversal and the
// original twiddle recurrence so an audio frame only does the butterflies.
struct FftPlan {
    struct Twiddle { double re, im; };
    std::vector<size_t> reversed;
    std::vector<Twiddle> forward, inverse;

    explicit FftPlan(size_t n) : reversed(n), forward(n - 1), inverse(n - 1) {
        for (size_t i = 1, j = 0; i < n; ++i) {
            size_t bit = n >> 1;
            for (; j & bit; bit >>= 1) j ^= bit;
            j ^= bit;
            reversed[i] = j;
        }
        fill_twiddles(n, -2.0, forward);
        fill_twiddles(n, 2.0, inverse);
    }

    static void fill_twiddles(size_t n, double sign, std::vector<Twiddle>& twiddles) {
        for (size_t half = 1; half < n; half <<= 1) {
            const double angle = sign * 3.14159265358979323846 / (double)(2 * half);
            const double wr = cos(angle), wi = sin(angle);
            double cr = 1.0, ci = 0.0;
            for (size_t k = 0; k < half; ++k) {
                twiddles[half - 1 + k] = {cr, ci};
                const double next = cr*wr - ci*wi;
                ci = cr*wi + ci*wr;
                cr = next;
            }
        }
    }
};

static const FftPlan& fft_plan(size_t n) {
    if (n == daf_frontend::NFFT) {
        static const FftPlan filter(daf_frontend::NFFT);
        return filter;
    }
    static const FftPlan alignment(daf_frontend::G_NFFT);
    return alignment;
}

static void fft_inplace(std::vector<float>& re, std::vector<float>& im, bool inv) {
    const size_t n = re.size();
    const auto& plan = fft_plan(n);
    const auto& twiddles = inv ? plan.inverse : plan.forward;
    for (size_t i = 1; i < n; ++i) {
        const size_t j = plan.reversed[i];
        if (i < j) { std::swap(re[i], re[j]); std::swap(im[i], im[j]); }
    }
    for (size_t half = 1; half < n; half <<= 1) {
        const auto* stage = twiddles.data() + half - 1;
        for (size_t i = 0; i < n; i += 2 * half) {
            for (size_t k = 0; k < half; ++k) {
                const float ur = re[i+k], ui = im[i+k];
                const double cr = stage[k].re, ci = stage[k].im;
                const float vr = (float)(re[i+k+half]*cr - im[i+k+half]*ci);
                const float vi = (float)(re[i+k+half]*ci + im[i+k+half]*cr);
                re[i+k] = ur + vr;      im[i+k] = ui + vi;
                re[i+k+half] = ur - vr; im[i+k+half] = ui - vi;
            }
        }
    }
    if (inv) {
        const float scale = 1.0f / (float)n;
        for (size_t i = 0; i < n; ++i) { re[i] *= scale; im[i] *= scale; }
    }
}

// rfft of x (n real) -> nb = n/2+1 bins
static void rfft(const float* x, int n, float* outr, float* outi) {
    static thread_local std::vector<float> re, im;
    re.assign(x, x + n); im.assign(n, 0.0f);
    fft_inplace(re, im, false);
    for (int k = 0; k <= n / 2; k++) { outr[k] = re[k]; outi[k] = im[k]; }
}

// irfft: nb = n/2+1 bins (hermitian) -> n real samples
static void irfft(const float* br, const float* bi, int n, float* out) {
    static thread_local std::vector<float> re, im;
    re.assign(n, 0.0f); im.assign(n, 0.0f);
    for (int k = 0; k <= n / 2; k++) { re[k] = br[k]; im[k] = bi[k]; }
    for (int k = 1; k < n / 2; k++) { re[n-k] = br[k]; im[n-k] = -bi[k]; }
    fft_inplace(re, im, true);
    for (int i = 0; i < n; i++) out[i] = re[i];
}

void daf_reset(daf_frontend& fe) {
    const int N = daf_frontend::N, NB = daf_frontend::NB, M = daf_frontend::M;
    fe.Hr.assign((size_t)N*NB + 16, 0); fe.Hi.assign((size_t)N*NB + 16, 0);
    fe.Xr_r.assign((size_t)N*NB + 16, 0); fe.Xr_i.assign((size_t)N*NB + 16, 0);
    fe.spectrum_head = 0;
    fe.P.assign((size_t)N*NB + 16, daf_frontend::P_INIT);
    fe.x_old.assign(M, 0);
    fe.p_idx = 0;
    fe.hg.assign(8, 0);
    fe.hb.assign((size_t)NB*16, 0);
    fe.hp.assign((size_t)N*8, 0);
    fe.gcc_Sr.assign(daf_frontend::G_NFFT/2 + 1, 0);
    fe.gcc_Si.assign(daf_frontend::G_NFFT/2 + 1, 0);
    fe.mic_ring.assign(daf_frontend::G_WIN, 0);
    fe.ref_ring.assign(daf_frontend::G_WIN, 0);
    fe.gcc_head = 0;
    fe.n_seen = 0;
    fe.gcc_maxrms = 1e-12f;
    fe.gcc_best = 0;
    fe.gcc_conf = 0.0f;
    fe.cur_shift = 0;
    fe.gcc_locked = false;
    fe.earlier_lag = -1;
    fe.ref_dline.assign(daf_frontend::G_MAXLAG + daf_frontend::M, 0);
    fe.ref_dpos = 0;
}

// torch GRUCell: gates [r,z,n]; h' = (1-z)*n + z*h
template <size_t Inputs, size_t Gates>
static void gru_cell(const float* x, float* h,
                     const std::array<float, Inputs * Gates>& wih,
                     const std::array<float, Gates * (Gates / 3)>& whh,
                     const std::array<float, Gates>& bih,
                     const std::array<float, Gates>& bhh) {
    constexpr size_t nh = Gates / 3;
    auto gi = bih;
    auto gh = bhh;
    for (size_t input = 0; input < Inputs; ++input)
        for (size_t gate = 0; gate < Gates; ++gate)
            gi[gate] += wih[input * Gates + gate] * x[input];
    for (size_t input = 0; input < nh; ++input)
        for (size_t gate = 0; gate < Gates; ++gate)
            gh[gate] += whh[input * Gates + gate] * h[input];
    for (size_t i = 0; i < nh; ++i) {
        const float r = 1.0f / (1.0f + expf(-(gi[i] + gh[i])));
        const float z = 1.0f / (1.0f + expf(-(gi[nh+i] + gh[nh+i])));
        const float n = tanhf(gi[2*nh+i] + r * gh[2*nh+i]);
        h[i] = (1.0f - z) * n + z * h[i];
    }
}

// LayerNorm over the first 6 features (cos features pass through raw)
static void cos_ln(const float* in, float* out, const float* w, const float* b, int k) {
    float mean = 0;
    for (int i = 0; i < 6; i++) mean += in[i];
    mean /= 6.0f;
    float var = 0;
    for (int i = 0; i < 6; i++) { const float d = in[i] - mean; var += d * d; }
    var /= 6.0f;
    const float inv = 1.0f / sqrtf(var + 1e-5f);
    for (int i = 0; i < 6; i++) out[i] = (in[i] - mean) * inv * w[i] + b[i];
    for (int i = 6; i < k; i++) out[i] = in[i];
}

static inline float log10e(float x) { return log10f(x + 1e-10f); }

static void copy_gcc_window(const std::vector<float>& ring, size_t head, float* output) {
    // Keep the original oldest-to-newest order for both the RMS sum and FFT.
    output = std::copy(ring.begin() + head, ring.end(), output);
    std::copy(ring.begin(), ring.begin() + head, output);
}

// ── GCC-PHAT (gated growing sum); updates fe.cur_shift every hop ───────────
static void gcc_update(daf_frontend& fe) {
    // A locked positive shift makes earlier echoes non-causal. Probe a
    // fresh window every 2 s, independent of old levels and accumulated
    // peaks. A zero shift already covers the full causal delay range.
    const bool probe = fe.gcc_locked;
    if (probe && (!fe.cur_shift ||
        (fe.n_seen - daf_frontend::G_WIN) % (4 * daf_frontend::G_HOP) >= daf_frontend::M))
        return;
    const int W = daf_frontend::G_WIN, NF = daf_frontend::G_NFFT;
    static thread_local std::vector<float> Xr(NF/2+1), Xi(NF/2+1), Dr(NF/2+1), Di(NF/2+1);
    static thread_local std::vector<float> pad(NF), c(NF);
    copy_gcc_window(fe.ref_ring, fe.gcc_head, pad.data());
    float rms = 0;
    for (int i = 0; i < W; i++) rms += pad[i] * pad[i];
    rms = sqrtf(rms / W);
    fe.gcc_maxrms = std::max(fe.gcc_maxrms, rms);
    const bool keep = rms > fe.gcc_maxrms * powf(10.0f, -daf_frontend::G_GATE_DB / 20.0f);
    if (probe) {
        if (rms == 0) return;
        std::fill(fe.gcc_Sr.begin(), fe.gcc_Sr.end(), 0.f);
        std::fill(fe.gcc_Si.begin(), fe.gcc_Si.end(), 0.f);
    }
    // A gated-out window leaves the accumulated spectrum and its peak intact.
    // The delay lock check below still runs at the same cadence.
    int best = fe.gcc_best;
    float conf = fe.gcc_conf;
    if (keep || probe) {
        std::memset(pad.data() + W, 0, (NF - W) * sizeof(float));
        rfft(pad.data(), NF, Xr.data(), Xi.data());
        copy_gcc_window(fe.mic_ring, fe.gcc_head, pad.data());
        rfft(pad.data(), NF, Dr.data(), Di.data());
        for (int k = 0; k <= NF/2; k++) {
            const float sr = Dr[k]*Xr[k] + Di[k]*Xi[k];     // D * conj(X)
            const float si = Di[k]*Xr[k] - Dr[k]*Xi[k];
            const float mag = sqrtf(sr*sr + si*si) + 1e-9f;
            fe.gcc_Sr[k] += sr / mag;
            fe.gcc_Si[k] += si / mag;
        }
        irfft(fe.gcc_Sr.data(), fe.gcc_Si.data(), NF, c.data());
        best = 0;
        float peak = c[0], asum = 0;
        for (int l = 0; l < daf_frontend::G_MAXLAG; l++) {
            // An earlier echo may also have reversed polarity.
            const float score = probe ? fabsf(c[l]) : c[l];
            if (score > peak) { peak = score; best = l; }
            asum += fabsf(c[l]);
        }
        conf = peak / (asum / daf_frontend::G_MAXLAG + 1e-12f);
    }
    if (probe) {
        // Require two consistent peaks before disturbing a learned path.
        // Fall back to the raw reference, which covers all G_MAXLAG lags.
        if (conf > daf_frontend::G_CONF_THR && best < fe.cur_shift) {
            if (fe.earlier_lag >= 0 && std::abs(best - fe.earlier_lag) <= daf_frontend::M)
                fe.cur_shift = 0;
            fe.earlier_lag = best;
        } else {
            fe.earlier_lag = -1;
        }
        return;
    }
    fe.gcc_best = best;
    fe.gcc_conf = conf;
    fe.cur_shift = (conf > daf_frontend::G_CONF_THR)
        ? std::max(0, best - daf_frontend::M) / daf_frontend::M * daf_frontend::M
        : 0;
    if (conf > daf_frontend::G_CONF_THR && fe.n_seen >= daf_frontend::LOCK_AFTER)
        fe.gcc_locked = true;
}

// Preserve the accumulation order across partitions while keeping each tile's
// frequency-bin sums in registers, including the second prediction.
static void predict_echo(const daf_frontend& fe, float* yr, float* yi) {
    constexpr int NB = daf_frontend::NB, N = daf_frontend::N;
    for (int k0 = 0; k0 < NB; k0 += 16) {
        const int kn = std::min(16, NB - k0);
        float ar[16] = {}, ai[16] = {};
        for (int p = 0; p < N; ++p) {
            const float* hr = fe.Hr.data() + p * NB + k0;
            const float* hi = fe.Hi.data() + p * NB + k0;
            const size_t reference = fe.reference_partition(p) + k0;
            const float* xr = fe.Xr_r.data() + reference;
            const float* xi = fe.Xr_i.data() + reference;
            for (int k = 0; k < 16; ++k) {
                ar[k] += hr[k] * xr[k] - hi[k] * xi[k];
                ai[k] += hr[k] * xi[k] + hi[k] * xr[k];
            }
        }
        std::copy_n(ar, kn, yr + k0);
        std::copy_n(ai, kn, yi + k0);
    }
}

// ── one M-sample filter block ──────────────────────────────────────────────
static void daf_block(daf_frontend& fe, const float* d_cur, const float* x_cur,
                      float* e_out) {
    const int M = daf_frontend::M, N = daf_frontend::N, NB = daf_frontend::NB,
              NF = daf_frontend::NFFT;
    static thread_local std::vector<float> xn(NF), Xr_(NB), Xi_(NB),
        Yr(NB), Yi(NB), buf(NF), Er(NB), Ei(NB), Dr(NB), Di(NB), X2(NB),
        fb(10), fbn(18), fg(10), gbin(NB), spart(N),
        mu((size_t)N*NB), meanP(NB), fbins((size_t)NB*10);

    // analysis
    std::memcpy(xn.data(), fe.x_old.data(), M * sizeof(float));
    std::memcpy(xn.data() + M, x_cur, M * sizeof(float));
    std::memcpy(fe.x_old.data(), x_cur, M * sizeof(float));
    rfft(xn.data(), NF, Xr_.data(), Xi_.data());

    // Advance the history without moving the older spectra.
    fe.spectrum_head = (fe.spectrum_head + N - 1) % N;
    const size_t newest = fe.reference_partition(0);
    std::memcpy(fe.Xr_r.data() + newest, Xr_.data(), NB * sizeof(float));
    std::memcpy(fe.Xr_i.data() + newest, Xi_.data(), NB * sizeof(float));

    predict_echo(fe, Yr.data(), Yi.data());
    irfft(Yr.data(), Yi.data(), NF, buf.data());
    for (int i = 0; i < M; i++) e_out[i] = d_cur[i] - buf[M + i];

    // spectra of e and d (zero-padded first half)
    std::memset(xn.data(), 0, M * sizeof(float));
    std::memcpy(xn.data() + M, e_out, M * sizeof(float));
    rfft(xn.data(), NF, Er.data(), Ei.data());
    std::memcpy(xn.data() + M, d_cur, M * sizeof(float));
    rfft(xn.data(), NF, Dr.data(), Di.data());

    // X2 + meanP — k-tiled like the echo prediction.
    {
        float* __restrict x2 = X2.data(); float* __restrict mp_ = meanP.data();
        for (int k0 = 0; k0 < NB; k0 += 16) {
            const int kn = std::min(16, NB - k0);
            float a2[16] = {0}, am[16] = {0};
            for (int p = 0; p < N; p++) {
                const size_t reference = fe.reference_partition(p) + k0;
                const float* __restrict xr = &fe.Xr_r[reference];
                const float* __restrict xi = &fe.Xr_i[reference];
                const float* __restrict pp = &fe.P[(size_t)p*NB] + k0;
                for (int k = 0; k < 16; k++) {
                    a2[k] += xr[k]*xr[k] + xi[k]*xi[k];
                    am[k] += pp[k];
                }
            }
            for (int k = 0; k < kn; k++) { x2[k0+k] = a2[k]; mp_[k0+k] = am[k]; }
        }
    }
    for (int k = 0; k < NB; k++) meanP[k] /= (float)N;

    // ── controller features ──
    const float ce = 1e-9f;
    for (int k = 0; k < NB; k++) {
        const float Xa = sqrtf(Xr_[k]*Xr_[k] + Xi_[k]*Xi_[k]);
        const float Ea = sqrtf(Er[k]*Er[k] + Ei[k]*Ei[k]);
        const float Ya = sqrtf(Yr[k]*Yr[k] + Yi[k]*Yi[k]);
        const float Da = sqrtf(Dr[k]*Dr[k] + Di[k]*Di[k]);
        float* f = &fbins[(size_t)k*10];
        f[0] = log10e(Xa*Xa); f[1] = log10e(X2[k]); f[2] = log10e(Da*Da);
        f[3] = log10e(Ea*Ea); f[4] = log10e(Ya*Ya); f[5] = log10e(meanP[k]);
        f[6] = (Er[k]*Dr[k] + Ei[k]*Di[k]) / (Ea*Da + ce);
        f[7] = (Dr[k]*Yr[k] + Di[k]*Yi[k]) / (Da*Ya + ce);
        f[8] = (Er[k]*Yr[k] + Ei[k]*Yi[k]) / (Ea*Ya + ce);
        f[9] = (Xr_[k]*Dr[k] + Xi_[k]*Di[k]) / (Xa*Da + ce);
    }
    // global branch: fg = mean over bins, LN6+raw -> GRU(10->8)
    std::fill(fg.begin(), fg.end(), 0.0f);
    for (int k = 0; k < NB; k++)
        for (int j = 0; j < 10; j++) fg[j] += fbins[(size_t)k*10 + j];
    for (int j = 0; j < 10; j++) fg[j] /= (float)NB;
    const auto& weights = fe.weights;
    cos_ln(fg.data(), fb.data(), weights.g_ln_w.data(), weights.g_ln_b.data(), 10);
    gru_cell<10>(fb.data(), fe.hg.data(), weights.g_wih, weights.g_whh,
                 weights.g_bih, weights.g_bhh);
    // per-bin backbone: [LN6(f)|cos|ctx8] -> GRU(18->16) -> g = 2σ(head)
    for (int k = 0; k < NB; k++) {
        cos_ln(&fbins[(size_t)k*10], fbn.data(), weights.b_ln_w.data(), weights.b_ln_b.data(), 10);
        std::memcpy(fbn.data() + 10, fe.hg.data(), 8 * sizeof(float));
        gru_cell<18>(fbn.data(), &fe.hb[(size_t)k*16], weights.b_wih, weights.b_whh,
                     weights.b_bih, weights.b_bhh);
        float z = weights.head_b[0];
        for (int i = 0; i < 16; i++) z += weights.head_w[i] * fe.hb[(size_t)k*16 + i];
        gbin[k] = 2.0f / (1.0f + expf(-z));
    }
    // per-partition branch: [LN2(logH2,logP)|ctx8] -> GRU(10->8) -> s = 2σ
    for (int p = 0; p < N; p++) {
        float h2 = 0, pm = 0;
        const float* hr = &fe.Hr[(size_t)p*NB]; const float* hi = &fe.Hi[(size_t)p*NB];
        const float* pp = &fe.P[(size_t)p*NB];
        for (int k = 0; k < NB; k++) { h2 += hr[k]*hr[k] + hi[k]*hi[k]; pm += pp[k]; }
        float f2[2] = { log10e(h2 / NB), log10e(pm / NB) };
        float mean = 0.5f*(f2[0]+f2[1]);
        float var = 0.5f*((f2[0]-mean)*(f2[0]-mean) + (f2[1]-mean)*(f2[1]-mean));
        const float inv = 1.0f / sqrtf(var + 1e-5f);
        float in10[10];
        in10[0] = (f2[0]-mean)*inv*weights.p_ln_w[0] + weights.p_ln_b[0];
        in10[1] = (f2[1]-mean)*inv*weights.p_ln_w[1] + weights.p_ln_b[1];
        std::memcpy(in10 + 2, fe.hg.data(), 8 * sizeof(float));
        gru_cell<10>(in10, &fe.hp[(size_t)p*8], weights.p_wih, weights.p_whh,
                     weights.p_bih, weights.p_bhh);
        float z = weights.p_head_b[0];
        for (int i = 0; i < 8; i++) z += weights.p_head_w[i] * fe.hp[(size_t)p*8 + i];
        spart[p] = 2.0f / (1.0f + expf(-z));
    }

    // ── Kalman update ──
    // A stale or zero H cannot replenish P by itself (issue #17).
    // Bound the prior relative to unexplained energy, before computing
    // the gain. Cap the contribution from near-end speech. Shared across
    // partitions, so the extra divisions run only once per bin.
    constexpr float quiet = 1e-5f, reserve = 1e-3f;
    float noise[NB], min_prior[NB], max_gain[NB];
    for (int k = 0; k < NB; ++k) {
        noise[k] = (Er[k]*Er[k] + Ei[k]*Ei[k]) / (float)N;
        min_prior[k] = std::min(reserve, 0.001f * noise[k] / (X2[k] + 1e-8f));
        // NLMS stability projection: mu * X2 <= 2, independent of partition.
        max_gain[k] = 2.0f / std::max(X2[k], 1e-30f);
    }
    const float A2 = daf_frontend::A_DECAY * daf_frontend::A_DECAY;
    for (int p = 0; p < N; p++) {
        float* __restrict pp = &fe.P[(size_t)p*NB];
        const float* __restrict hr = &fe.Hr[(size_t)p*NB];
        const float* __restrict hi = &fe.Hi[(size_t)p*NB];
        float* __restrict mp = &mu[(size_t)p*NB];
        const float* __restrict x2_ = X2.data(); const float* __restrict gb_ = gbin.data();
        for (int k = 0; k < NB; k++) {
            const float prior = std::max(pp[k], min_prior[k]);
            const float Pe = 0.5f * prior * x2_[k] + noise[k];
            float m_ = prior / (Pe + 1e-10f);
            m_ *= gb_[k] * spart[p];
            m_ = std::min(m_, max_gain[k]);
            const float fac = std::max(1.0f - 0.5f * m_ * x2_[k], 0.0f);
            const float next = A2 * fac * prior + (1.0f - A2) * (hr[k]*hr[k] + hi[k]*hi[k]);
            // Keep startup uncertainty and restore a reserve during quiet.
            pp[k] = x2_[k] < quiet ? std::max(pp[k], reserve) : std::max(next, 1e-12f);
            mp[k] = m_;
        }
    }
    // H += E * mu * conj(Xr)   (+ K_ITER-1 data-reuse repeats with refreshed E)
    for (int it = 0; it < daf_frontend::K_ITER; it++) {
        const float* er = Er.data(); const float* ei = Ei.data();
        static thread_local std::vector<float> E2r(NB), E2i(NB);
        if (it > 0) {
            predict_echo(fe, Yr.data(), Yi.data());
            irfft(Yr.data(), Yi.data(), NF, buf.data());
            std::memset(xn.data(), 0, M * sizeof(float));
            for (int i = 0; i < M; i++) xn[M + i] = d_cur[i] - buf[M + i];
            rfft(xn.data(), NF, E2r.data(), E2i.data());
            er = E2r.data(); ei = E2i.data();
        }
        for (int p = 0; p < N; p++) {
            float* __restrict hr = &fe.Hr[(size_t)p*NB];
            float* __restrict hi = &fe.Hi[(size_t)p*NB];
            const size_t reference = fe.reference_partition(p);
            const float* __restrict xr = &fe.Xr_r[reference];
            const float* __restrict xi = &fe.Xr_i[reference];
            const float* __restrict mp = &mu[(size_t)p*NB];
            const float* __restrict err = er; const float* __restrict eii = ei;
            for (int k = 0; k < NB; k++) {
                // E * mu * conj(X)
                hr[k] += mp[k] * (err[k]*xr[k] + eii[k]*xi[k]);
                hi[k] += mp[k] * (eii[k]*xr[k] - err[k]*xi[k]);
            }
        }
    }
    // round-robin overlap-save constraint
    {
        float* hr = &fe.Hr[(size_t)fe.p_idx*NB]; float* hi = &fe.Hi[(size_t)fe.p_idx*NB];
        irfft(hr, hi, NF, buf.data());
        std::memset(buf.data() + M, 0, M * sizeof(float));
        rfft(buf.data(), NF, hr, hi);
        fe.p_idx = (fe.p_idx + 1) % N;
    }
}

void daf_process(daf_frontend& fe, const float* mic, const float* ref,
                 int hop, float* e_out) {
    const int M = daf_frontend::M, W = daf_frontend::G_WIN;
    const int DL = (int)fe.ref_dline.size();
    for (int o = 0; o < hop; o += M) {
        // The GCC window contains whole blocks, so writes never straddle its end.
        static_assert(W % M == 0);
        std::memcpy(fe.mic_ring.data() + fe.gcc_head, mic + o, M * sizeof(float));
        std::memcpy(fe.ref_ring.data() + fe.gcc_head, ref + o, M * sizeof(float));
        fe.gcc_head = (fe.gcc_head + M) % W;
        // The reference delay and every write position are block-aligned.
        std::memcpy(fe.ref_dline.data() + fe.ref_dpos, ref + o, M * sizeof(float));
        fe.n_seen += M;
        if (fe.n_seen >= W &&
            ((fe.n_seen - W) % daf_frontend::G_HOP) < M)
            gcc_update(fe);
        const size_t shift = static_cast<size_t>(fe.cur_shift);
        const size_t position = (fe.ref_dpos + DL - shift) % DL;
        static constexpr float silence[M] = {};
        const float* xs = fe.n_seen - M >= fe.cur_shift ? fe.ref_dline.data() + position : silence;
        fe.ref_dpos = (fe.ref_dpos + M) % DL;
        daf_block(fe, mic + o, xs, e_out + o);
    }

}

}  // namespace

// Callers own a single streaming context and supply complete 128-sample blocks.
extern "C" void* noisetrim_localvqe_create(const float* weights, size_t count) noexcept {
    if (!weights || count != ControllerWeights::count) return nullptr;
    try {
        fft_plan(daf_frontend::NFFT);
        fft_plan(daf_frontend::G_NFFT);
        auto engine = std::make_unique<daf_frontend>();
        std::memcpy(&engine->weights, weights, sizeof(engine->weights));
        daf_reset(*engine);
        return engine.release();
    } catch (...) {
        return nullptr;
    }
}

extern "C" void noisetrim_localvqe_destroy(void* engine) noexcept {
    delete static_cast<daf_frontend*>(engine);
}

extern "C" int noisetrim_localvqe_reset(void* engine) noexcept {
    try {
        daf_reset(*static_cast<daf_frontend*>(engine));
        return 0;
    } catch (...) {
        return -1;
    }
}

extern "C" int noisetrim_localvqe_process(
    void* engine, const float* microphone, const float* speaker, int samples, float* output) noexcept {
    if (samples <= 0 || samples % daf_frontend::M != 0) return -1;
    try {
        daf_process(*static_cast<daf_frontend*>(engine), microphone, speaker, samples, output);
        return 0;
    } catch (...) {
        return -1;
    }
}

#if defined(NOISETRIM_LOCALVQE_AVX2)
#if defined(__clang__)
#pragma clang attribute pop
#else
#pragma GCC pop_options
#endif
#endif
