#pragma once

#if defined(__linux__)
#include "../../linux/kernels.h" // AVX512-VNNI or AVX2
#else

#include "dot_product.h"

#include <cstdint>

namespace asr {

// One to four quantized activation rows times a packed weight matrix. Load the
// rows once. Any thread can then run a separate range of 32-output tiles.
class TileProduct {
public:
    static constexpr int kMaxInput = 5120;
    int in, out, rows;
    const float *bias, *sums;
    const uint8_t* tiles;
    bool residual = false;
    // Each output row, its input step, and its zero point times that step.
    float* y[4]{};
    float step[4]{}, shift[4]{};

    // Set the fields above before loading. 4-bit weights need a multiple of 16
    // inputs, and whole tiles of 32 outputs unless there are four rows. 8-bit
    // weights take one or four rows and a multiple of 4 inputs.
    void loadNibbles(const float* const* x, int zero = 0);
    void loadBytes(const float* const* x);

    int tileCount() const { return (out + 31) / 32; }
    void run(int first, int last) const;

private:
    Kernel kernel = Kernel::neon;
    bool bytes = false;
    int32_t start[4]{};
    // The interleaved order depends on the kernel.
    alignas(64) int8_t q[4 * kMaxInput];

    void store(int r, int output, int32x4_t sum, const float* scales) const;
    template <typename Dot, int R, int V> void nibbles(int first, int last) const;
    template <typename Dot, int R> void wholeBytes(int first, int last) const;
    template <typename Dot> void dispatch(int first, int last) const;
    __attribute__((target("i8mm"))) void nibblePairs(int first, int last) const;
};

} // namespace asr

#endif
