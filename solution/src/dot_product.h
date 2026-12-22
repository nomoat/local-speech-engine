#pragma once

#include <arm_neon.h>
#if defined(VOICEASR_RUNTIME_CPU)
#include <sys/sysctl.h>
#endif

namespace asr {

// The baseline iOS 17 CPU does not have SDOT. Keep the fast instruction in a
// separately targeted function, selected once per projection, never per lane.
struct HardwareDot {
    __attribute__((target("dotprod"), always_inline))
    static inline int32x4_t add(int32x4_t sum, int8x16_t w, int8x16_t x) {
        return vdotq_s32(sum, w, x);
    }
};

struct NeonDot {
    static inline int32x4_t add(int32x4_t sum, int8x16_t w, int8x16_t x) {
        const auto low = vpaddlq_s16(vmull_s8(vget_low_s8(w), vget_low_s8(x)));
        const auto high = vpaddlq_s16(vmull_high_s8(w, x));
        return vaddq_s32(sum, vpaddq_s32(low, high));
    }
};

inline bool hasHardwareDot() {
#if defined(VOICEASR_TEST_BASELINE)
    return false;
#elif defined(VOICEASR_RUNTIME_CPU)
    static const bool supported = [] {
        int flag = 0;
        size_t bytes = sizeof(flag);
        return sysctlbyname("hw.optional.arm.FEAT_DotProd", &flag, &bytes, nullptr, 0) == 0 && flag;
    }();
    return supported;
#else
    // The desktop executable already targets Apple Silicon.
    return true;
#endif
}

} // namespace asr
