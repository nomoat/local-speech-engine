#include "engine.h"
#include "dot_product.h"

#include <Accelerate/Accelerate.h>
#include <arm_neon.h>
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>

namespace asr {

void PackedLinear::embedding(int token, float* dst) const {
    assert(token >= 0 && token < out);
    const auto* tile = tiles + (token / 32) * (16 * in + 256);
    const auto* scales = reinterpret_cast<const float*>(tile + 16 * in);
    float scale = scales[token % 32];
    for (int i = 0; i < in; i += 4) {
        const auto* pair = tile + i / 4 * 64 + token % 32 * 2;
        dst[i] = ((pair[0] & 15) - 8) * scale;
        dst[i + 1] = ((pair[0] >> 4) - 8) * scale;
        dst[i + 2] = ((pair[1] & 15) - 8) * scale;
        dst[i + 3] = ((pair[1] >> 4) - 8) * scale;
    }
}

// One signed 8-bit activation vector times a 4-bit matrix. Both input and
// output zero-point corrections are constant over the inner products.
template <typename Dot>
static void packedVector(const PackedLinear& layer, const float* x, float* y, bool residual) {
    const auto& [in, out, bias, sums, tiles, inputScale] = layer;
    assert(in % 16 == 0 && in <= 4096 && out % 32 == 0);
    float step = inputScale;
    int zero = 0;
    if (!step) {
        // Only the vocabulary head uses a dynamic asymmetric quantizer.
        float low, high;
        vDSP_minv(x, 1, &low, in);
        vDSP_maxv(x, 1, &high, in);
        // Include zero in the range, including for constant inputs.
        high = std::max(high, 0.f);
        low = std::min(low, 0.f);
        step = std::max(1.e-12f, (high - low) / 255.f);
        zero = int(std::clamp(std::nearbyint(127.f - high / step), -127.f, 127.f));
    }

    alignas(64) int8_t q[4096];
    int sum = 0;
    const auto quantize = [&](const float* src) {
        int32x4_t v = vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(src), 1.f / step));
        return vqmovn_s32(vaddq_s32(v, vdupq_n_s32(zero)));
    };
    for (int i = 0; i < in; i += 16) {
        int16x8_t a = vcombine_s16(quantize(x + i), quantize(x + i + 4));
        int16x8_t b = vcombine_s16(quantize(x + i + 8), quantize(x + i + 12));
        int8x16_t u = vmaxq_s8(vcombine_s8(vqmovn_s16(a), vqmovn_s16(b)), vdupq_n_s8(-127));
        vst1q_s8(q + i, u);
        sum += vaddlvq_s8(u);
    }

    const auto* ptr = tiles;
    for (int row = 0; row < out; row += 32) {
        int32x4_t acc[8];
        for (auto& v : acc) v = vdupq_n_s32(-8 * sum);
        for (int i = 0; i < in; i += 4, ptr += 64) {
            int32_t word;
            std::memcpy(&word, q + i, 4);
            int8x16_t a = vreinterpretq_s8_s32(vdupq_n_s32(word));
// Each vector of 16 packed bytes covers 8 rows and 4 inputs.
// Interleaving its nibbles gives two sets of 4 dot products.
#pragma clang loop unroll(full)
            for (int j = 0; j < 4; ++j) {
                uint8x16_t packed = vld1q_u8(ptr + j * 16);
                auto lo = vreinterpretq_s8_u8(vandq_u8(packed, vdupq_n_u8(15)));
                auto hi = vreinterpretq_s8_u8(vshrq_n_u8(packed, 4));
                acc[2 * j] = Dot::add(acc[2 * j], vzip1q_s8(lo, hi), a);
                acc[2 * j + 1] = Dot::add(acc[2 * j + 1], vzip2q_s8(lo, hi), a);
            }
        }
        const auto* scales = reinterpret_cast<const float*>(ptr);
        for (int j = 0; j < 8; ++j) {
            int channel = row + 4 * j;
            auto base = vld1q_f32(bias + channel);
            if (zero) base = vfmsq_n_f32(base, vld1q_f32(sums + channel), zero * step);
            auto scale = vmulq_n_f32(vld1q_f32(scales + 4 * j), step);
            auto result = vfmaq_f32(base, vcvtq_f32_s32(acc[j]), scale);
            if (residual) result = vaddq_f32(result, vld1q_f32(y + channel));
            vst1q_f32(y + channel, result);
        }
        ptr += 256;
    }
}

template __attribute__((target("dotprod")))
void packedVector<HardwareDot>(const PackedLinear&, const float*, float*, bool);

void PackedLinear::vector(const float* x, float* y, bool residual) const {
    if (hasHardwareDot())
        packedVector<HardwareDot>(*this, x, y, residual);
    else
        packedVector<NeonDot>(*this, x, y, residual);
}

} // namespace asr
