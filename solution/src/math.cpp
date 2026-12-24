#include "engine.h"
#include "kernels.h"
#include "profile.h"
#include "worker_tuning.h"

#include <Accelerate/Accelerate.h>
#include <algorithm>
#include <cassert>
#include <cmath>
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
static float inputStep(const Linear& w, const float* row) {
    if (w.inputScale) return w.inputScale;
    float magnitude;
    vDSP_maxmgv(row, 1, &magnitude, w.in);
    // An empty patch quantizes to zero with any step.
    return magnitude ? magnitude / 127 : 1;
}

static void quantize(const Linear& w, Matrix& x) {
    assert(x.cols % 4 == 0);
    for (int r = 0; r < x.rows; ++r) {
        float* row = x[r];
        const float scale = inputStep(w, row);
        for (int i = 0; i < x.cols; i += 4) {
            auto v = vrndnq_f32(vmulq_n_f32(vld1q_f32(row + i), 1.f / scale));
            v = vmaxq_f32(vdupq_n_f32(-127), vminq_f32(v, vdupq_n_f32(127)));
            vst1q_f32(row + i, vmulq_n_f32(v, scale));
        }
    }
}

static void bind(TileProduct& product, const Linear& w, Matrix& y, int first, int rows, bool residual) {
    product.in = w.in;
    product.out = w.out;
    product.rows = rows;
    product.bias = w.bias;
    product.sums = w.sums;
    product.tiles = w.tiles;
    product.residual = residual;
    for (int r = 0; r < rows; ++r) product.y[r] = y[first + r];
}

// The 8-bit layers have 8.7 million coefficients. Use them in place instead of
// expanding them to Float32 for each streaming step. Exact integer sums round
// differently from a Float32 product, which can change a close token decision.
static void projectBytes(const Linear& w, const Matrix& x, Matrix& y, bool residual) {
    TileProduct product;
    for (int first = 0; first < x.rows;) {
        const int rows = x.rows - first >= 4 ? 4 : 1;
        bind(product, w, y, first, rows, residual);
        const float* input[4];
        for (int r = 0; r < rows; ++r) {
            input[r] = x[first + r];
            product.step[r] = inputStep(w, input[r]);
        }
        product.loadBytes(input);
        product.run(0, product.tileCount());
        first += rows;
    }
}

static void runParallel(const TileProduct& product, int workers) {
    if (workers == 1) {
        product.run(0, product.tileCount());
        return;
    }
    struct Work {
        const TileProduct& product;
        int workers;
    } work{product, workers};
    dispatch_apply_f(workers, DISPATCH_APPLY_AUTO, &work, [](void* context, size_t i) {
        const auto& [p, n] = *static_cast<Work*>(context);
        p.run(int(i) * p.tileCount() / n, int(i + 1) * p.tileCount() / n);
    });
}

// A streaming step has four acoustic rows. Reuse each packed weight vector
// for all of them instead of expanding the encoder at every step.
static void projectGroup(const Linear& w, const Matrix& x, Matrix& y, bool residual) {
    Timer timer(Stage::projection);
    TileProduct product;
    bind(product, w, y, 0, 4, residual);
    std::fill_n(product.step, 4, w.inputScale);
    const float* input[4] = {x[0], x[1], x[2], x[3]};
    product.loadNibbles(input);
    const int workers = projectionWorkers();
#if defined(VOICEASR_RUNTIME_CPU)
    if (!workers && w.in == kAcoustic && w.out == 3072) {
        thread_local WorkerTuning tuning;
        const int candidate = tuning.next();
        const auto start = WorkerTuning::Clock::now();
        runParallel(product, candidate);
        tuning.observe(start);
        return;
    }
#endif
    runParallel(product, workers ? workers : 4);
}

static void project(const Linear& w, Matrix& x, Matrix& y, bool residual) {
    assert(x.cols == w.in && y.cols == w.out && x.rows == y.rows);
    if (w.bits == 8) return projectBytes(w, x, y, residual);
    if (x.rows == 4) return projectGroup(w, x, y, residual);
    // File mode encodes many rows at once, which pays for the expansion.
    quantize(w, x);
    // Reuse space for one dense weight matrix.
    thread_local std::vector<float> scratch;
    size_t count = size_t(w.out) * w.in;
    if (scratch.size() < count) scratch.resize(count);
    w.expand(scratch.data());
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, x.rows, w.out, w.in, 1, x[0], w.in,
                scratch.data(), w.in, residual, y[0], w.out);
    for (int i = 0; i < y.rows; ++i) vDSP_vadd(y[i], 1, w.bias, 1, y[i], 1, w.out);
}

Matrix Linear::operator()(Matrix x) const {
    Matrix y(x.rows, out);
    project(*this, x, y, false);
    return y;
}

void Linear::add(Matrix x, Matrix& residual) const { project(*this, x, residual, true); }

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
