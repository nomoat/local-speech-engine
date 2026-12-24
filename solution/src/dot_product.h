#pragma once

#include <arm_neon.h>
#include <atomic>
#include <sys/sysctl.h>

namespace asr {

// x holds one group of four input bytes for each of up to four activation
// rows. Every 32-bit lane of w holds the matching coefficients of one output.
// SDOT is not part of the arm64 baseline for iOS 17. Keep the fast instruction in
// separately targeted functions, selected once per projection, never per lane.
template <int row> inline int8x16_t inputGroup(int8x16_t x) {
    return vreinterpretq_s8_s32(vdupq_laneq_s32(vreinterpretq_s32_s8(x), row));
}

struct HardwareDot {
    template <int R, int V>
    __attribute__((target("dotprod"), always_inline))
    static inline void add(int32x4_t (&sum)[R][V], int i, int8x16_t w, int8x16_t x) {
        sum[0][i] = vdotq_s32(sum[0][i], w, inputGroup<0>(x));
        if constexpr (R > 1) sum[1][i] = vdotq_s32(sum[1][i], w, inputGroup<1>(x));
        if constexpr (R > 2) {
            sum[2][i] = vdotq_s32(sum[2][i], w, inputGroup<2>(x));
            sum[3][i] = vdotq_s32(sum[3][i], w, inputGroup<3>(x));
        }
    }
};

struct NeonDot {
    // Neither operand can be -128, so a pair of products fits in 16 bits.
    static inline int32x4_t one(int32x4_t sum, int8x16_t w, int8x16_t x) {
        const auto pairs = vpaddq_s16(vmull_s8(vget_low_s8(w), vget_low_s8(x)), vmull_high_s8(w, x));
        return vpadalq_s16(sum, pairs);
    }
    template <int R, int V>
    static inline void add(int32x4_t (&sum)[R][V], int i, int8x16_t w, int8x16_t x) {
        sum[0][i] = one(sum[0][i], w, inputGroup<0>(x));
        if constexpr (R > 1) sum[1][i] = one(sum[1][i], w, inputGroup<1>(x));
        if constexpr (R > 2) {
            sum[2][i] = one(sum[2][i], w, inputGroup<2>(x));
            sum[3][i] = one(sum[3][i], w, inputGroup<3>(x));
        }
    }
};

// All kernels compute the same integers. They differ only in speed.
enum class Kernel { automatic, neon, dot, matrix };

inline bool cpuFeature(const char* name) {
    int flag = 0;
    size_t bytes = sizeof(flag);
    return sysctlbyname(name, &flag, &bytes, nullptr, 0) == 0 && flag;
}

inline bool supports(Kernel kernel) {
#if defined(VOICEASR_TEST_BASELINE)
    return kernel <= Kernel::neon;
#else
#if defined(VOICEASR_RUNTIME_CPU)
    static const bool dot = cpuFeature("hw.optional.arm.FEAT_DotProd");
#else
    // The desktop executable already targets Apple Silicon.
    constexpr bool dot = true;
#endif
    static const bool matrix = dot && cpuFeature("hw.optional.arm.FEAT_I8MM");
    return kernel == Kernel::matrix ? matrix : kernel != Kernel::dot || dot;
#endif
}

inline bool hasHardwareDot() { return supports(Kernel::dot); }

// Tests can pin a supported kernel. Applications leave this automatic.
inline std::atomic<Kernel> requestedKernel{Kernel::automatic};

inline Kernel activeKernel() {
    const auto kernel = requestedKernel.load(std::memory_order_relaxed);
    if (kernel != Kernel::automatic) return kernel;
    if (supports(Kernel::matrix)) return Kernel::matrix;
    return supports(Kernel::dot) ? Kernel::dot : Kernel::neon;
}

} // namespace asr
