#pragma once
#include <arm_neon.h>
#include <cstdint>
namespace asr {
// Same interface as the arm64 TileProduct in solution/src/kernels.h, for AVX512-VNNI or AVX2.
#if defined(__AVX512VNNI__)
using Integers = __m512i;
#else
using Integers = __m256i;
#endif
class TileProduct {
public:
    static constexpr int kMaxInput = 5120;
    int in, out, rows;
    const float *bias, *sums;
    const uint8_t* tiles;
    bool residual = false;
    float* y[4]{};
    float step[4]{}, shift[4]{};
    void loadNibbles(const float* const* x, int zero = 0);
    void loadBytes(const float* const* x);
    int tileCount() const { return (out + 31) / 32; }
    void run(int first, int last) const;
    void runParallel() const;

private:
    bool bytes = false;
    int32_t start[4]{};
    alignas(64) int32_t q[4][kMaxInput / 4]; // Four quantized inputs per value.
    void store(int r, int output, Integers sum, const float* scales) const;
    template <int R> void nibbles(int first, int last) const;
    template <int R> void wholeBytes(int first, int last) const;
};
} // namespace asr
