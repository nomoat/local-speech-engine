#include "engine.h"

#include <Accelerate/Accelerate.h>
#include <algorithm>
#include <cassert>
#include <cmath>
#include <utility>

namespace asr {
namespace {

// 3x3 stride-two convolution with one zero cell of padding on each side.
// Only materialize a strip of the patch matrix at a time.
Matrix subsample(const Matrix& x, int width, int channels, const Linear& weights) {
    int height = x.rows / width;
    int stride = std::max(4, channels);
    int outWidth = width / 2;
    Matrix y(height / 2 * outWidth, 256);
    constexpr int strip = 2048;
    for (int start = 0; start < y.rows; start += strip) {
        int count = std::min(strip, y.rows - start);
        Matrix patches(count, 9 * stride);
        for (int i = 0; i < count; ++i) {
            int t = 2 * ((start + i) / outWidth), f = 2 * ((start + i) % outWidth);
            for (int j = 0; j < 9; ++j) {
                int r = t + j / 3 - 1, c = f + j % 3 - 1;
                if (r < 0 || r >= height || c < 0 || c >= width) continue;
                std::copy_n(x[r * width + c], channels, patches[i] + j * stride);
            }
        }
        Matrix tile = weights(std::move(patches));
        float zero = 0;
        vDSP_vthr(tile[0], 1, &zero, y[start], 1, tile.data.size());
    }
    return y;
}

Matrix frontend(const Model& m, const Matrix& input) {
    Matrix x = input;
    x.rows *= kBands;
    x.cols = 1;
    x = subsample(x, kBands, 1, m.conv1);
    x = subsample(x, kBands / 2, 256, m.conv2);
    // The projection consumes channels first, then 20 frequency cells.
    Matrix flat(input.rows / 4, 256 * 20);
    for (int t = 0; t < flat.rows; ++t) vDSP_mtrans(x[t * 20], 1, flat[t], 1, 256, 20);
    return m.convOut(std::move(flat));
}

void feedForward(Matrix& x, const Norm& norm, const Linear& up, const Linear& down) {
    Matrix hidden = up(norm(x));
    gelu(hidden[0], hidden.data.size());
    down.add(std::move(hidden), x);
}

void rotate(float* x, const float* cosines, const float* sines) {
    // The 110 real channels in a head are stored as two padded groups of 55.
    for (int i = 0; i < 55; ++i) {
        float a = x[i], b = x[i + 64];
        x[i] = a * cosines[i] - b * sines[i];
        x[i + 64] = b * cosines[i] + a * sines[i];
    }
    std::fill_n(x + 55, 9, 0.f);
    std::fill_n(x + 119, 9, 0.f);
}

void attend(Matrix& x, const AcousticBlock& b, const float* rotary) {
    const int n = x.rows;
    assert(n % 4 == 0 && n <= 8192);
    Matrix qkv = b.qkv(b.beforeAttention(x));
    Matrix result(n, kHidden), scores(n, n);
    for (int head = 0; head < 8; ++head) {
        float* q = qkv[0] + head * 128;
        float* k = q + kHidden;
        float* v = k + kHidden;
        for (int i = 0; i < n; ++i) {
            const float* cosines = rotary + i * 55;
            const float* sines = cosines + 8192 * 55;
            rotate(q + i * qkv.cols, cosines, sines);
            rotate(k + i * qkv.cols, cosines, sines);
        }
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, n, n, 128, 1.f / std::sqrt(110.f), q,
                    qkv.cols, k, qkv.cols, 0, scores[0], n);
        // Each group of four rows can see its own group and all earlier ones.
        for (int i = 0; i < n; ++i) {
            int visible = (i / 4 + 1) * 4;
            softmax(scores[i], visible);
            std::fill(scores[i] + visible, scores[i] + n, 0.f);
        }
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, n, 128, n, 1, scores[0], n, v,
                    qkv.cols, 0, result[0] + head * 128, kHidden);
    }
    b.attentionOut.add(std::move(result), x);
}

void convolve(Matrix& x, const AcousticBlock& b) {
    Matrix gate = b.gate(b.beforeConv(x));
    Matrix y(x.rows, kAcoustic);
    for (int i = 0; i < x.rows; ++i) {
        float* a = gate[i];
        float* z = a + kAcoustic;
        vDSP_vneg(z, 1, z, 1, kAcoustic);
        vvexpf(z, z, &kAcoustic);
        for (int c = 0; c < kAcoustic; ++c) a[c] /= 1.f + z[c];
    }
    // The five-tap depthwise convolution resets at each 160 ms boundary.
    // Kernel storage is [channel / 4][tap][channel % 4].
    for (int i = 0; i < x.rows; ++i) {
        float* dst = y[i];
        std::copy_n(b.bias, kAcoustic, dst);
        for (int tap = 0; tap < 5; ++tap) {
            int pos = i % 4 + tap - 2;
            if (pos < 0 || pos >= 4) continue;
            const float* a = gate[i + tap - 2];
            for (int c = 0; c < kAcoustic; ++c)
                dst[c] += a[c] * b.kernel[(c / 4 * 5 + tap) * 4 + c % 4];
        }
        b.afterDepthwise.apply(dst, dst);
    }
    gelu(y[0], y.data.size());
    b.pointwise.add(std::move(y), x);
}

} // namespace

Matrix encode(const Model& m, const Matrix& input) {
    Matrix x = frontend(m, input);
    for (const auto& b : m.encoder) {
        feedForward(x, b.beforeFF, b.up, b.down);
        attend(x, b, m.rotary);
        convolve(x, b);
        feedForward(x, b.beforeFF2, b.up2, b.down2);
        for (int i = 0; i < x.rows; ++i) b.final.apply(x[i], x[i]);
    }
    for (int i = 0; i < x.rows; ++i) m.encoderNorm.apply(x[i], x[i]);
    x.rows /= 4;
    x.cols *= 4;
    return m.audio(std::move(x));
}

} // namespace asr
