#include "engine.h"

#include <Accelerate/Accelerate.h>
#include <arm_neon.h>
#include <algorithm>
#include <cassert>
#include <cmath>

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

static void project(const Linear& w, Matrix& x, Matrix& y, float beta) {
    assert(x.cols == w.in && y.cols == w.out && x.rows == y.rows);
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
