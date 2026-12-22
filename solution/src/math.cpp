#include "engine.h"
#include "dot_product.h"
#include "worker_tuning.h"

#include <Accelerate/Accelerate.h>
#include <arm_neon.h>
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <dispatch/dispatch.h>

namespace asr {

void Norm::apply(const float* src, float* dst) const {
    float mean;
    vDSP_meanv(src, 1, &mean, width);
    mean = -mean;
    vDSP_vsadd(src, 1, &mean, dst, 1, width);
    float variance;
    vDSP_measqv(dst, 1, &variance, width);
    float inv = 1.f / std::sqrt(variance + 1e-5f);
    for (int i = 0; i < width; ++i) dst[i] = dst[i] * inv * gain[i] + shift[i];
}

Matrix Norm::operator()(const Matrix& x) const {
    assert(x.cols == width);
    Matrix y(x.rows, width);
    for (int i = 0; i < x.rows; ++i) apply(x[i], y[i]);
    return y;
}

// The two strided convolutions quantize each input patch independently.
// The other projections use calibration steps from the acoustic model.
static void quantize(Matrix& x, float step) {
    assert(x.cols % 4 == 0);
    for (int r = 0; r < x.rows; ++r) {
        float scale = step;
        if (!scale) {
            float magnitude;
            vDSP_maxmgv(x[r], 1, &magnitude, x.cols);
            if (!magnitude) continue;
            scale = magnitude / 127;
        }
        float* row = x[r];
        for (int i = 0; i < x.cols; i += 4) {
            auto v = vrndnq_f32(vmulq_n_f32(vld1q_f32(row + i), 1.f / scale));
            v = vmaxq_f32(vdupq_n_f32(-127), vminq_f32(v, vdupq_n_f32(127)));
            vst1q_f32(row + i, vmulq_n_f32(v, scale));
        }
    }
}

// A streaming step has four acoustic rows. Expanding the whole encoder to
// Float32 for every step costs more than the actual products. Reuse each
// packed weight vector for all four rows, keeping accumulators in registers.
namespace {
struct GroupProduct {
    const Linear& w;
    Matrix& y;
    float beta;
    alignas(64) int8_t q[4][4096];
    int sums[4];
    int workers = 4;

    void prepare(const Matrix& x) {
        for (int r = 0; r < 4; ++r) {
            const auto narrow = [&](const float* p) {
                return vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(p), 1.f / w.inputScale)));
            };
            int sum = 0;
            for (int i = 0; i < w.in; i += 16) {
                const float* p = x[r] + i;
                auto a = vqmovn_s16(vcombine_s16(narrow(p), narrow(p + 4)));
                auto b = vqmovn_s16(vcombine_s16(narrow(p + 8), narrow(p + 12)));
                auto v = vmaxq_s8(vcombine_s8(a, b), vdupq_n_s8(-127));
                vst1q_s8(q[r] + i, v);
                sum += vaddlvq_s8(v);
            }
            sums[r] = -8 * sum;
        }
    }

    template <typename Dot> void run(int worker) const {
        int tiles = (w.out + 31) / 32;
        for (int tile = worker * tiles / workers; tile < (worker + 1) * tiles / workers; ++tile) {
            const auto* base = w.tiles + size_t(tile) * (16 * w.in + 256);
            const auto* scales = reinterpret_cast<const float*>(base + 16 * w.in);
            for (int half = 0; half < 2; ++half) {
                int row = tile * 32 + half * 16;
                if (row >= w.out) break;
                int32x4_t acc[4][4];
                for (int r = 0; r < 4; ++r)
                    for (auto& a : acc[r]) a = vdupq_n_s32(sums[r]);
                const auto* ptr = base + half * 32;
                for (int i = 0; i < w.in; i += 4, ptr += 64) {
                    int8x16_t weights[4];
#pragma clang loop unroll(full)
                    for (int j = 0; j < 2; ++j) {
                        auto pair = vld1q_u8(ptr + j * 16);
                        auto low = vandq_u8(pair, vdupq_n_u8(15));
                        auto high = vshrq_n_u8(pair, 4);
                        weights[j * 2] = vreinterpretq_s8_u8(vzip1q_u8(low, high));
                        weights[j * 2 + 1] = vreinterpretq_s8_u8(vzip2q_u8(low, high));
                    }
#pragma clang loop unroll(full)
                    for (int r = 0; r < 4; ++r) {
                        int32_t word;
                        std::memcpy(&word, q[r] + i, 4);
                        auto v = vreinterpretq_s8_s32(vdupq_n_s32(word));
#pragma clang loop unroll(full)
                        for (int j = 0; j < 4; ++j)
                            acc[r][j] = Dot::add(acc[r][j], weights[j], v);
                    }
                }
                for (int j = 0; j < 4; ++j) {
                    int column = row + j * 4;
                    auto scale = vmulq_n_f32(vld1q_f32(scales + half * 16 + j * 4), w.inputScale);
                    auto bias = vld1q_f32(w.bias + column);
                    for (int r = 0; r < 4; ++r) {
                        auto result = vfmaq_f32(bias, vcvtq_f32_s32(acc[r][j]), scale);
                        auto* dst = y[r] + column;
                        if (beta) result = vaddq_f32(result, vld1q_f32(dst));
                        vst1q_f32(dst, result);
                    }
                }
            }
        }
    }
};

template __attribute__((target("dotprod"))) void GroupProduct::run<HardwareDot>(int) const;

template <typename Dot> void multiply(GroupProduct& product) {
    if (product.workers == 1) {
        product.run<Dot>(0);
        return;
    }
    dispatch_apply_f(product.workers, DISPATCH_APPLY_AUTO, &product, [](void* ctx, size_t i) {
        static_cast<GroupProduct*>(ctx)->run<Dot>(int(i));
    });
}

void runProduct(GroupProduct& product) {
    if (hasHardwareDot())
        multiply<HardwareDot>(product);
    else
        multiply<NeonDot>(product);
}
} // namespace

static void project(const Linear& w, Matrix& x, Matrix& y, float beta) {
    assert(x.cols == w.in && y.cols == w.out && x.rows == y.rows);
    if (x.rows == 4 && w.bits == 4 && w.in <= 4096 && w.in % 16 == 0 && w.out % 16 == 0 && w.inputScale) {
        GroupProduct product{w, y, beta, {}, {}};
        product.prepare(x);
#if defined(VOICEASR_RUNTIME_CPU)
        const int workers = workerCount();
        if (!workers && w.in == kAcoustic && w.out == 3072) {
            thread_local WorkerTuning tuning;
            product.workers = tuning.next();
            const auto start = WorkerTuning::Clock::now();
            runProduct(product);
            tuning.observe(start);
            return;
        }
        if (workers) product.workers = workers;
#endif
        runProduct(product);
        return;
    }
    quantize(x, w.inputScale);
    // Reuse space for one dense weight matrix (at most 18 MB).
    thread_local std::vector<float> scratch;
    size_t count = size_t(w.out) * w.in;
    if (scratch.size() < count) scratch.resize(count);
    w.expand(scratch.data());
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, x.rows, w.out, w.in, 1, x[0], w.in,
                scratch.data(), w.in, beta, y[0], w.out);
    for (int i = 0; i < y.rows; ++i) vDSP_vadd(y[i], 1, w.bias, 1, y[i], 1, w.out);
}

Matrix Linear::operator()(Matrix x) const {
    Matrix y(x.rows, out);
    project(*this, x, y, 0);
    return y;
}

void Linear::add(Matrix x, Matrix& residual) const { project(*this, x, residual, 1); }

void gelu(float* x, int n) {
    // Tanh approximation, tiled to avoid a second full activation matrix.
    alignas(64) float tmp[4096];
    while (n > 0) {
        int count = std::min(n, 4096);
        for (int i = 0; i < count; ++i) {
            float a = x[i];
            tmp[i] = 0.7978845608f * a * (1 + 0.044715f * a * a);
        }
        vvtanhf(tmp, tmp, &count);
        for (int i = 0; i < count; ++i) x[i] *= .5f * (1 + tmp[i]);
        x += count;
        n -= count;
    }
}

void softmax(float* x, int n) {
    float peak;
    vDSP_maxv(x, 1, &peak, n);
    peak = -peak;
    vDSP_vsadd(x, 1, &peak, x, 1, n);
    vvexpf(x, x, &n);
    float sum;
    vDSP_sve(x, 1, &sum, n);
    float scale = 1.f / sum;
    vDSP_vsmul(x, 1, &scale, x, 1, n);
}

} // namespace asr
