#include "engine.h"
#include "kernels.h"
#include "profile.h"

#include <Accelerate/Accelerate.h>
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

#if !defined(__linux__) // linux/kernels.cpp has the x86-64 kernels.
void TileProduct::loadNibbles(const float* const* x, int zero) {
    assert(in % 16 == 0 && in <= kMaxInput && (rows == 4 ? out % 16 : out % 32) == 0);
    kernel = activeKernel();
    bytes = false;
    // The matrix kernel is only written for four rows.
    if (kernel == Kernel::matrix && rows != 4) kernel = Kernel::dot;
    float inverse[4]{};
    int total[4]{};
    for (int r = 0; r < rows; ++r) inverse[r] = 1.f / step[r];
    for (int i = 0; i < in; i += 16) {
        int8x16_t v[4];
        for (int r = 0; r < 4; ++r) {
            if (r >= rows) {
                v[r] = vdupq_n_s8(0);
                continue;
            }
            const auto narrow = [&](const float* p) {
                const auto n = vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(p), inverse[r]));
                return vqmovn_s32(vaddq_s32(n, vdupq_n_s32(zero)));
            };
            const float* p = x[r] + i;
            const auto a = vqmovn_s16(vcombine_s16(narrow(p), narrow(p + 4)));
            const auto b = vqmovn_s16(vcombine_s16(narrow(p + 8), narrow(p + 12)));
            v[r] = vmaxq_s8(vcombine_s8(a, b), vdupq_n_s8(-127));
            total[r] += vaddlvq_s8(v[r]);
        }
        // Low nibbles hold the even inputs and high nibbles the odd ones.
        // Splitting the activations the same way, once, is cheaper than
        // interleaving the nibbles of every weight.
        const auto even01 = vuzp1q_s8(v[0], v[1]), even23 = vuzp1q_s8(v[2], v[3]);
        const auto odd01 = vuzp2q_s8(v[0], v[1]), odd23 = vuzp2q_s8(v[2], v[3]);
        int8_t* dst = q + 4 * i;
        if (kernel == Kernel::matrix) {
            // Sixteen inputs: two rows of eight bytes in each vector.
            vst1q_s8(dst, even01);
            vst1q_s8(dst + 16, even23);
            vst1q_s8(dst + 32, odd01);
            vst1q_s8(dst + 48, odd23);
        } else {
            // Twice eight inputs: four rows of four bytes in each vector.
            const auto e01 = vreinterpretq_s32_s8(even01), e23 = vreinterpretq_s32_s8(even23);
            const auto o01 = vreinterpretq_s32_s8(odd01), o23 = vreinterpretq_s32_s8(odd23);
            vst1q_s8(dst, vreinterpretq_s8_s32(vuzp1q_s32(e01, e23)));
            vst1q_s8(dst + 16, vreinterpretq_s8_s32(vuzp1q_s32(o01, o23)));
            vst1q_s8(dst + 32, vreinterpretq_s8_s32(vuzp2q_s32(e01, e23)));
            vst1q_s8(dst + 48, vreinterpretq_s8_s32(vuzp2q_s32(o01, o23)));
        }
    }
    // Stored codes are the coefficients plus eight.
    for (int r = 0; r < rows; ++r) start[r] = -8 * total[r];
}

void TileProduct::loadBytes(const float* const* x) {
    assert(in % 4 == 0 && in <= kMaxInput && out % 16 == 0 && (rows == 1 || rows == 4));
    kernel = activeKernel();
    bytes = true;
    for (int r = 0; r < rows; ++r) {
        const float inverse = 1.f / step[r];
        for (int i = 0; i < in; i += 4) {
            const auto n = vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(x[r] + i), inverse)));
            const auto v = vmax_s8(vqmovn_s16(vcombine_s16(n, n)), vdup_n_s8(-127));
            const int32_t group = vget_lane_s32(vreinterpret_s32_s8(v), 0);
            std::memcpy(q + 4 * i + 4 * r, &group, sizeof(group));
        }
    }
}

inline __attribute__((always_inline)) void TileProduct::store(int r, int output, int32x4_t sum,
                                                              const float* scales) const {
    auto base = vld1q_f32(bias + output);
    if (shift[r]) base = vfmsq_n_f32(base, vld1q_f32(sums + output), shift[r]);
    const auto scale = vmulq_n_f32(vld1q_f32(scales), step[r]);
    auto result = vfmaq_f32(base, vcvtq_f32_s32(sum), scale);
    float* dst = y[r] + output;
    if (residual) result = vaddq_f32(result, vld1q_f32(dst));
    vst1q_f32(dst, result);
}

// R activation rows and 4 V outputs at a time, with all sums in registers.
template <typename Dot, int R, int V> void TileProduct::nibbles(int first, int last) const {
    for (int tile = first; tile < last; ++tile) {
        const auto* base = tiles + size_t(tile) * (16 * in + 256);
        const auto* scales = reinterpret_cast<const float*>(base + 16 * in);
        for (int part = 0; part < 8; part += V) {
            const int output = tile * 32 + part * 4;
            if (output >= out) break;
            int32x4_t sum[R][V];
            for (int r = 0; r < R; ++r)
                for (auto& v : sum[r]) v = vdupq_n_s32(start[r]);
            const auto* w = base + part * 8;
            const auto* x = q;
            for (int i = 0; i < in; i += 8, w += 128, x += 32) {
                const auto even = vld1q_s8(x), odd = vld1q_s8(x + 16);
#pragma clang loop unroll(full)
                for (int j = 0; j < V / 2; ++j) {
                    // Join the two byte pairs of each output: inputs 0-3 and 4-7.
                    const auto a = vreinterpretq_u16_u8(vld1q_u8(w + j * 16));
                    const auto b = vreinterpretq_u16_u8(vld1q_u8(w + j * 16 + 64));
                    const auto near = vreinterpretq_u8_u16(vzip1q_u16(a, b));
                    const auto far = vreinterpretq_u8_u16(vzip2q_u16(a, b));
                    const auto mask = vdupq_n_u8(15);
                    Dot::add(sum, 2 * j, vreinterpretq_s8_u8(vandq_u8(near, mask)), even);
                    Dot::add(sum, 2 * j, vreinterpretq_s8_u8(vshrq_n_u8(near, 4)), odd);
                    Dot::add(sum, 2 * j + 1, vreinterpretq_s8_u8(vandq_u8(far, mask)), even);
                    Dot::add(sum, 2 * j + 1, vreinterpretq_s8_u8(vshrq_n_u8(far, 4)), odd);
                }
            }
            for (int j = 0; j < V; ++j)
                for (int r = 0; r < R; ++r) store(r, output + 4 * j, sum[r][j], scales + 4 * (part + j));
        }
    }
}

// With FEAT_I8MM, one instruction multiplies two outputs by two activation
// rows over eight inputs. SDOT covers half as many products. That is not a
// measure of speed, which depends on the processor.
void TileProduct::nibblePairs(int first, int last) const {
    for (int tile = first; tile < last; ++tile) {
        const auto* base = tiles + size_t(tile) * (16 * in + 256);
        const auto* scales = reinterpret_cast<const float*>(base + 16 * in);
        for (int half = 0; half < 2; ++half) {
            const int output = tile * 32 + half * 16;
            if (output >= out) break;
            int32x4_t sum[2][8];
            for (int p = 0; p < 2; ++p) {
                const int32x4_t initial = {start[2 * p], start[2 * p + 1], start[2 * p], start[2 * p + 1]};
                for (auto& v : sum[p]) v = initial;
            }
            const auto* w = base + half * 32;
            const auto* x = q;
            for (int i = 0; i < in; i += 16, w += 256, x += 64) {
                const int8x16_t even[2] = {vld1q_s8(x), vld1q_s8(x + 16)};
                const int8x16_t odd[2] = {vld1q_s8(x + 32), vld1q_s8(x + 48)};
#pragma clang loop unroll(full)
                for (int j = 0; j < 2; ++j) {
                    // Gather the eight bytes, or sixteen inputs, of each output.
                    const auto a = vreinterpretq_u16_u8(vld1q_u8(w + j * 16));
                    const auto b = vreinterpretq_u16_u8(vld1q_u8(w + j * 16 + 64));
                    const auto c = vreinterpretq_u16_u8(vld1q_u8(w + j * 16 + 128));
                    const auto d = vreinterpretq_u16_u8(vld1q_u8(w + j * 16 + 192));
                    const auto ab0 = vreinterpretq_u32_u16(vzip1q_u16(a, b));
                    const auto ab1 = vreinterpretq_u32_u16(vzip2q_u16(a, b));
                    const auto cd0 = vreinterpretq_u32_u16(vzip1q_u16(c, d));
                    const auto cd1 = vreinterpretq_u32_u16(vzip2q_u16(c, d));
                    const uint32x4_t pairs[4] = {vzip1q_u32(ab0, cd0), vzip2q_u32(ab0, cd0),
                                                 vzip1q_u32(ab1, cd1), vzip2q_u32(ab1, cd1)};
#pragma clang loop unroll(full)
                    for (int k = 0; k < 4; ++k) {
                        const auto packed = vreinterpretq_u8_u32(pairs[k]);
                        const auto low = vreinterpretq_s8_u8(vandq_u8(packed, vdupq_n_u8(15)));
                        const auto high = vreinterpretq_s8_u8(vshrq_n_u8(packed, 4));
#pragma clang loop unroll(full)
                        for (int p = 0; p < 2; ++p) {
                            auto& s = sum[p][4 * j + k];
                            s = vmmlaq_s32(vmmlaq_s32(s, low, even[p]), high, odd[p]);
                        }
                    }
                }
            }
            for (int j = 0; j < 4; ++j) {
                for (int p = 0; p < 2; ++p) {
                    const auto a = sum[p][2 * j], b = sum[p][2 * j + 1];
                    const auto* scale = scales + half * 16 + 4 * j;
                    store(2 * p, output + 4 * j, vuzp1q_s32(a, b), scale);
                    store(2 * p + 1, output + 4 * j, vuzp2q_s32(a, b), scale);
                }
            }
        }
    }
}

template <typename Dot, int R> void TileProduct::wholeBytes(int first, int last) const {
    for (int tile = first; tile < last; ++tile) {
        const auto* base = tiles + size_t(tile) * (32 * in + 256);
        const auto* scales = reinterpret_cast<const float*>(base + 32 * in);
        for (int half = 0; half < 2; ++half) {
            const int output = tile * 32 + half * 16;
            if (output >= out) break;
            int32x4_t sum[R][4];
            for (auto& row : sum)
                for (auto& v : row) v = vdupq_n_s32(0);
            const auto* w = reinterpret_cast<const int8_t*>(base) + half * 64;
            const auto* x = q;
            for (int i = 0; i < in; i += 4, w += 128, x += 16) {
                int8x16_t input;
                if constexpr (R == 1) {
                    // loadBytes leaves the groups of absent rows unset.
                    int32_t group;
                    std::memcpy(&group, x, sizeof(group));
                    input = vreinterpretq_s8_s32(vsetq_lane_s32(group, vdupq_n_s32(0), 0));
                } else {
                    input = vld1q_s8(x);
                }
#pragma clang loop unroll(full)
                for (int j = 0; j < 4; ++j) Dot::add(sum, j, vld1q_s8(w + j * 16), input);
            }
            for (int j = 0; j < 4; ++j)
                for (int r = 0; r < R; ++r)
                    store(r, output + 4 * j, sum[r][j], scales + half * 16 + 4 * j);
        }
    }
}

template __attribute__((target("dotprod"))) void TileProduct::nibbles<HardwareDot, 1, 8>(int, int) const;
template __attribute__((target("dotprod"))) void TileProduct::nibbles<HardwareDot, 2, 8>(int, int) const;
template __attribute__((target("dotprod"))) void TileProduct::nibbles<HardwareDot, 4, 4>(int, int) const;
template __attribute__((target("dotprod"))) void TileProduct::wholeBytes<HardwareDot, 1>(int, int) const;
template __attribute__((target("dotprod"))) void TileProduct::wholeBytes<HardwareDot, 4>(int, int) const;

template <typename Dot> void TileProduct::dispatch(int first, int last) const {
    if (bytes) {
        if (rows == 4) wholeBytes<Dot, 4>(first, last);
        else wholeBytes<Dot, 1>(first, last);
    } else if (rows == 4) {
        nibbles<Dot, 4, 4>(first, last);
    } else if (rows == 2) {
        nibbles<Dot, 2, 8>(first, last);
    } else {
        nibbles<Dot, 1, 8>(first, last);
    }
}

void TileProduct::run(int first, int last) const {
    if (kernel == Kernel::matrix && !bytes) nibblePairs(first, last);
    else if (kernel == Kernel::neon) dispatch<NeonDot>(first, last);
    else dispatch<HardwareDot>(first, last);
}

#endif

void PackedLinear::vectors(const float* x, float* y, int rows, bool residual) const {
    assert(rows == 1 || (rows == 2 && inputScale));
    TileProduct product;
    product.in = in;
    product.out = out;
    product.rows = rows;
    product.bias = bias;
    product.sums = sums;
    product.tiles = tiles;
    product.residual = residual;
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
    const float* input[2] = {x, x + in};
    for (int r = 0; r < rows; ++r) {
        product.y[r] = y + size_t(r) * out;
        product.step[r] = step;
        product.shift[r] = zero * step;
    }
    product.loadNibbles(input, zero);
#if defined(__linux__)
    product.runParallel();
#else
    product.run(0, product.tileCount());
#endif
}

} // namespace asr
