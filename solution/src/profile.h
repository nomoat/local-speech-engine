#pragma once

#include <array>
#include <atomic>
#include <cstdint>
#include <time.h>

namespace asr {

// Optional wall time on the calling thread, for comparing engine routes. The
// stages do not overlap. Disabled, each timer costs one relaxed load.
enum class Stage {
    features,         // PCM to log-mel
    frontend,         // 8-bit convolutions and projections
    projection,       // 4-bit encoder projections
    encoderAttention, // rotary, scores and history
    decoderProjection,
    decoderAttention,
    head,             // 64,000 token scores
    count
};

struct Profile {
    std::atomic<bool> enabled{false};
    std::array<std::atomic<uint64_t>, size_t(Stage::count)> stages{};
    std::atomic<uint64_t> total{0}, callerCPU{0};
    std::atomic<uint64_t> groups{0}, catchUpGroups{0}, decoderRows{0}, decoderPasses{0};

    void clear() {
        for (auto& stage : stages) stage = 0;
        total = callerCPU = groups = catchUpGroups = decoderRows = decoderPasses = 0;
    }
};

inline Profile profile;

inline bool profiling() { return profile.enabled.load(std::memory_order_relaxed); }

inline void count(std::atomic<uint64_t>& counter, uint64_t value) {
    counter.fetch_add(value, std::memory_order_relaxed);
}

class Timer {
    std::atomic<uint64_t>* const target;
    const clockid_t clock;
    const uint64_t start;

public:
    explicit Timer(std::atomic<uint64_t>& counter, clockid_t source = CLOCK_UPTIME_RAW)
        : target(profiling() ? &counter : nullptr), clock(source),
          start(target ? clock_gettime_nsec_np(source) : 0) {}
    explicit Timer(Stage stage) : Timer(profile.stages[size_t(stage)]) {}
    ~Timer() {
        if (target) count(*target, clock_gettime_nsec_np(clock) - start);
    }
    Timer(const Timer&) = delete;
    Timer& operator=(const Timer&) = delete;
};

} // namespace asr
