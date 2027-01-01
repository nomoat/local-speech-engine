// The x86-64 kernels of solution/src/packed.cpp. The integer sums are the same as in the arm64 kernels: the activations
// are rounded to nearest-even and clamped to -127..127, the weights are used in place. The build has one of two
// versions: AVX512-VNNI, or AVX2 for processors without it. Both compute the same sums.
#include "kernels.h"
#include "worker_tuning.h"

#include <algorithm>
#include <cassert>
#include <cstring>
#include <immintrin.h>

namespace asr {

void TileProduct::loadBytes(const float* const* x) {
    assert(in % 4 == 0 && in <= kMaxInput && (rows == 1 || rows == 4));
    bytes = true;
    for (int r = 0; r < rows; ++r) {
        const float inverse = 1.f / step[r];
        for (int i = 0; i < in; i += 4) {
            const auto n = _mm_cvtps_epi32(_mm_mul_ps(_mm_loadu_ps(x[r] + i), _mm_set1_ps(inverse)));
            const auto c = _mm_max_epi32(_mm_min_epi32(n, _mm_set1_epi32(127)), _mm_set1_epi32(-127));
            q[r][i / 4] = _mm_cvtsi128_si32(_mm_packs_epi16(_mm_packs_epi32(c, c), c));
        }
    }
}

// Eight inputs become two values: the even ones, then the odd ones. That is
// the order of the low and the high nibbles in two consecutive weight groups.
static inline __m128i split(__m128i v) {
    return _mm_shuffle_epi8(v, _mm_setr_epi8(0, 2, 4, 6, 1, 3, 5, 7, 8, 10, 12, 14, 9, 11, 13, 15));
}

#if defined(__AVX512VNNI__)

static inline __m128i quantized(const float* p, __m512 inverse, __m512i zero) {
    const auto n = _mm512_add_epi32(_mm512_cvtps_epi32(_mm512_mul_ps(_mm512_loadu_ps(p), inverse)), zero);
    return _mm512_cvtepi32_epi8(_mm512_max_epi32(_mm512_min_epi32(n, _mm512_set1_epi32(127)), _mm512_set1_epi32(-127)));
}

void TileProduct::loadNibbles(const float* const* x, int zero) {
    assert(in % 16 == 0 && in <= kMaxInput);
    bytes = false;
    const auto z = _mm512_set1_epi32(zero);
    for (int r = 0; r < rows; ++r) {
        const auto inverse = _mm512_set1_ps(1.f / step[r]);
        auto total = _mm512_setzero_si512();
        for (int i = 0; i < in; i += 16) {
            const auto v = quantized(x[r] + i, inverse, z);
            total = _mm512_add_epi32(total, _mm512_cvtepi8_epi32(v));
            _mm_store_si128(reinterpret_cast<__m128i*>(q[r] + i / 4), split(v));
        }
        start[r] = -8 * _mm512_reduce_add_epi32(total); // Stored codes are the coefficients plus eight.
    }
}

inline __attribute__((always_inline)) void TileProduct::store(int r, int output, __m512i sum,
                                                              const float* scales) const {
    auto base = _mm512_loadu_ps(bias + output);
    if (shift[r]) base = _mm512_fnmadd_ps(_mm512_loadu_ps(sums + output), _mm512_set1_ps(shift[r]), base);
    const auto scale = _mm512_mul_ps(_mm512_loadu_ps(scales), _mm512_set1_ps(step[r]));
    auto result = _mm512_fmadd_ps(_mm512_cvtepi32_ps(sum), scale, base);
    float* dst = y[r] + output;
    if (residual) result = _mm512_add_ps(result, _mm512_loadu_ps(dst));
    _mm512_storeu_ps(dst, result);
}

template <int R> void TileProduct::nibbles(int first, int last) const {
    const auto mask = _mm512_set1_epi8(15);
    // unpacklo/hi leave outputs 0-3, 8-11, 16-19, 24-27 and 4-7, 12-15, 20-23, 28-31.
    const auto low = _mm512_setr_epi32(0, 1, 2, 3, 16, 17, 18, 19, 4, 5, 6, 7, 20, 21, 22, 23);
    const auto high = _mm512_setr_epi32(8, 9, 10, 11, 24, 25, 26, 27, 12, 13, 14, 15, 28, 29, 30, 31);
    for (int tile = first; tile < last; ++tile) {
        const auto* base = tiles + size_t(tile) * (16 * in + 256);
        const auto* scales = reinterpret_cast<const float*>(base + 16 * in);
        __m512i a[R], b[R];
        for (int r = 0; r < R; ++r) a[r] = b[r] = _mm512_set1_epi32(start[r]);
        const auto* w = base;
        for (int i = 0; i < in / 4; i += 2, w += 128) {
            const auto near = _mm512_loadu_si512(w), far = _mm512_loadu_si512(w + 64);
            _mm_prefetch(reinterpret_cast<const char*>(w + 1024), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(w + 1088), _MM_HINT_T0);
            const auto lo = _mm512_unpacklo_epi16(near, far), hi = _mm512_unpackhi_epi16(near, far);
            const auto le = _mm512_and_si512(lo, mask), lo4 = _mm512_and_si512(_mm512_srli_epi16(lo, 4), mask);
            const auto he = _mm512_and_si512(hi, mask), hi4 = _mm512_and_si512(_mm512_srli_epi16(hi, 4), mask);
#pragma GCC unroll 4
            for (int r = 0; r < R; ++r) {
                const auto even = _mm512_set1_epi32(q[r][i]), odd = _mm512_set1_epi32(q[r][i + 1]);
                a[r] = _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(a[r], le, even), lo4, odd);
                b[r] = _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(b[r], he, even), hi4, odd);
            }
        }
        const int output = tile * 32;
        for (int r = 0; r < R; ++r) {
            store(r, output, _mm512_permutex2var_epi32(a[r], low, b[r]), scales);
            if (output + 16 < out) store(r, output + 16, _mm512_permutex2var_epi32(a[r], high, b[r]), scales + 16);
        }
    }
}

template <int R> void TileProduct::wholeBytes(int first, int last) const {
    const auto offset = _mm512_set1_epi8(char(0x80));
    for (int tile = first; tile < last; ++tile) {
        const auto* base = tiles + size_t(tile) * (32 * in + 256);
        const auto* scales = reinterpret_cast<const float*>(base + 32 * in);
        for (int half = 0; half < 2; ++half) {
            const int output = tile * 32 + half * 16;
            if (output >= out) break;
            // Unsigned activations are 128 too large. Subtract 128 times the weights.
            __m512i sum[R], extra = _mm512_setzero_si512();
            for (auto& s : sum) s = _mm512_setzero_si512();
            const auto* w = base + half * 64;
            for (int i = 0; i < in / 4; ++i, w += 128) {
                const auto v = _mm512_loadu_si512(w);
                extra = _mm512_dpbusd_epi32(extra, offset, v);
#pragma GCC unroll 4
                for (int r = 0; r < R; ++r)
                    sum[r] = _mm512_dpbusd_epi32(sum[r], _mm512_xor_si512(_mm512_set1_epi32(q[r][i]), offset), v);
            }
            for (int r = 0; r < R; ++r) store(r, output, _mm512_sub_epi32(sum[r], extra), scales + half * 16);
        }
    }
}

#elif defined(__AVX2__) && defined(__FMA__)

static inline __m256i quantized(const float* p, __m256 inverse, __m256i zero) {
    const auto n = _mm256_add_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(p), inverse)), zero);
    return _mm256_max_epi32(_mm256_min_epi32(n, _mm256_set1_epi32(127)), _mm256_set1_epi32(-127));
}

void TileProduct::loadNibbles(const float* const* x, int zero) {
    assert(in % 16 == 0 && in <= kMaxInput);
    bytes = false;
    const auto z = _mm256_set1_epi32(zero);
    for (int r = 0; r < rows; ++r) {
        const auto inverse = _mm256_set1_ps(1.f / step[r]);
        auto total = _mm256_setzero_si256();
        for (int i = 0; i < in; i += 16) {
            const auto a = quantized(x[r] + i, inverse, z), b = quantized(x[r] + i + 8, inverse, z);
            total = _mm256_add_epi32(total, _mm256_add_epi32(a, b));
            // packs works on each half alone: a0-3, b0-3, a4-7, b4-7. Put the quarters back in order.
            const auto words = _mm256_permute4x64_epi64(_mm256_packs_epi32(a, b), 0xd8);
            const auto v = _mm_packs_epi16(_mm256_castsi256_si128(words), _mm256_extracti128_si256(words, 1));
            _mm_store_si128(reinterpret_cast<__m128i*>(q[r] + i / 4), split(v));
        }
        alignas(32) int32_t lanes[8];
        _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), total);
        start[r] = 0;
        for (int v : lanes) start[r] -= 8 * v; // Stored codes are the coefficients plus eight.
    }
}

inline __attribute__((always_inline)) void TileProduct::store(int r, int output, __m256i sum,
                                                              const float* scales) const {
    auto base = _mm256_loadu_ps(bias + output);
    if (shift[r]) base = _mm256_fnmadd_ps(_mm256_loadu_ps(sums + output), _mm256_set1_ps(shift[r]), base);
    const auto scale = _mm256_mul_ps(_mm256_loadu_ps(scales), _mm256_set1_ps(step[r]));
    auto result = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sum), scale, base);
    float* dst = y[r] + output;
    if (residual) result = _mm256_add_ps(result, _mm256_loadu_ps(dst));
    _mm256_storeu_ps(dst, result);
}

template <int R> void TileProduct::nibbles(int first, int last) const {
    const auto mask = _mm256_set1_epi8(15);
    const auto ones = _mm256_set1_epi16(1);
    for (int tile = first; tile < last; ++tile) {
        const auto* base = tiles + size_t(tile) * (16 * in + 256);
        const auto* scales = reinterpret_cast<const float*>(base + 16 * in);
        const int halves = tile * 32 + 16 < out ? 2 : 1;
        __m256i sum[2][R][2];
        for (auto& half : sum)
            for (int r = 0; r < R; ++r) half[r][0] = half[r][1] = _mm256_set1_epi32(start[r]);
        // maddubs adds two products of at most 15 * 127. Eight of these pairs, or 30,480, fit in 16 bits. That is four
        // groups of eight inputs. Then widen the sums, and take the other 16 outputs while the weights are in cache.
        for (int i = 0; i < in / 4; i += 8) {
            const int end = std::min(i + 8, in / 4);
            for (int half = 0; half < halves; ++half) {
                const auto* w = base + size_t(i) * 64 + half * 32;
                __m256i a[R], b[R];
                for (int r = 0; r < R; ++r) a[r] = b[r] = _mm256_setzero_si256();
                for (int j = i; j < end; j += 2, w += 128) {
                    const auto near = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w));
                    const auto far = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 64));
                    _mm_prefetch(reinterpret_cast<const char*>(w + 1024), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(w + 1088), _MM_HINT_T0);
                    const auto lo = _mm256_unpacklo_epi16(near, far), hi = _mm256_unpackhi_epi16(near, far);
                    const auto le = _mm256_and_si256(lo, mask), lo4 = _mm256_and_si256(_mm256_srli_epi16(lo, 4), mask);
                    const auto he = _mm256_and_si256(hi, mask), hi4 = _mm256_and_si256(_mm256_srli_epi16(hi, 4), mask);
#pragma GCC unroll 4
                    for (int r = 0; r < R; ++r) {
                        const auto even = _mm256_set1_epi32(q[r][j]), odd = _mm256_set1_epi32(q[r][j + 1]);
                        a[r] = _mm256_add_epi16(_mm256_add_epi16(a[r], _mm256_maddubs_epi16(le, even)),
                                                _mm256_maddubs_epi16(lo4, odd));
                        b[r] = _mm256_add_epi16(_mm256_add_epi16(b[r], _mm256_maddubs_epi16(he, even)),
                                                _mm256_maddubs_epi16(hi4, odd));
                    }
                }
                for (int r = 0; r < R; ++r) {
                    sum[half][r][0] = _mm256_add_epi32(sum[half][r][0], _mm256_madd_epi16(a[r], ones));
                    sum[half][r][1] = _mm256_add_epi32(sum[half][r][1], _mm256_madd_epi16(b[r], ones));
                }
            }
        }
        for (int half = 0; half < halves; ++half)
            for (int r = 0; r < R; ++r) {
                // unpacklo/hi leave outputs 0-3, 8-11 and 4-7, 12-15.
                const auto a = sum[half][r][0], b = sum[half][r][1];
                const int output = tile * 32 + half * 16;
                store(r, output, _mm256_permute2x128_si256(a, b, 0x20), scales + half * 16);
                store(r, output + 8, _mm256_permute2x128_si256(a, b, 0x31), scales + half * 16 + 8);
            }
    }
}

template <int R> void TileProduct::wholeBytes(int first, int last) const {
    const auto ones = _mm256_set1_epi16(1);
    for (int tile = first; tile < last; ++tile) {
        const auto* base = tiles + size_t(tile) * (32 * in + 256);
        const auto* scales = reinterpret_cast<const float*>(base + 32 * in);
        for (int half = 0; half < 2; ++half) {
            const int output = tile * 32 + half * 16;
            if (output >= out) break;
            __m256i a[R], b[R]; // Outputs 0-7 and 8-15.
            for (int r = 0; r < R; ++r) a[r] = b[r] = _mm256_setzero_si256();
            const auto* w = base + half * 64;
            for (int i = 0; i < in / 4; ++i, w += 128) {
                const auto u = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w));
                const auto v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 32));
                // Move the sign of each weight to the activation. Two products are at most 2 * 128 * 127, in 16 bits.
                const auto au = _mm256_abs_epi8(u), av = _mm256_abs_epi8(v);
#pragma GCC unroll 4
                for (int r = 0; r < R; ++r) {
                    const auto x = _mm256_set1_epi32(q[r][i]);
                    a[r] = _mm256_add_epi32(a[r],
                                            _mm256_madd_epi16(_mm256_maddubs_epi16(au, _mm256_sign_epi8(x, u)), ones));
                    b[r] = _mm256_add_epi32(b[r],
                                            _mm256_madd_epi16(_mm256_maddubs_epi16(av, _mm256_sign_epi8(x, v)), ones));
                }
            }
            for (int r = 0; r < R; ++r) {
                store(r, output, a[r], scales + half * 16);
                store(r, output + 8, b[r], scales + half * 16 + 8);
            }
        }
    }
}

#else
#error "The kernels need AVX512-VNNI, or AVX2 with FMA."
#endif

void TileProduct::run(int first, int last) const {
    if (bytes)
        rows == 4 ? wholeBytes<4>(first, last) : wholeBytes<1>(first, last);
    else if (rows == 4)
        nibbles<4>(first, last);
    else if (rows == 2)
        nibbles<2>(first, last);
    else
        nibbles<1>(first, last);
}

// The decoder's projections. The result does not depend on the split.
void TileProduct::runParallel() const {
    const int tiles32 = tileCount(), workers = std::min(workerCount(), tiles32 / 16);
    if (workers < 2) return run(0, tiles32);
#pragma omp parallel for schedule(static, 1) num_threads(workers)
    for (int i = 0; i < workers; ++i) run(i * tiles32 / workers, (i + 1) * tiles32 / workers);
}

} // namespace asr
