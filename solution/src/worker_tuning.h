#pragma once

#if defined(VOICEASR_RUNTIME_CPU)
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#elif defined(__linux__)
#include <algorithm>
#include <cstdlib>
#endif

namespace asr {

// A streaming group has 48 projections of the same shape. Time a
// balanced subset of the work we actually needed to do, then keep the fastest
// median for the process. No microphone data, synthetic work or profiles stored.
#if defined(VOICEASR_RUNTIME_CPU)
inline std::atomic<int> selectedWorkers{0};

struct WorkerTuning {
    using Clock = std::chrono::steady_clock;
    int count = 0;
    std::array<std::array<long long, 7>, 3> times{};

    int next() const { return 1 << (count % 3); }

    void observe(Clock::time_point start) {
        const int slot = count % 3, round = count / 3;
        // Ignore each variant's first dispatch (thread pool / cache warm-up).
        if (round > 0) times[slot][round - 1] = (Clock::now() - start).count();
        if (++count < 24) return;
        int best = 0;
        for (int i = 0; i < 3; ++i) {
            std::sort(times[i].begin(), times[i].end());
            if (times[i][3] < times[best][3]) best = i;
        }
        selectedWorkers.store(1 << best, std::memory_order_relaxed);
        count = 0;
    }
};

inline int workerCount() { return selectedWorkers.load(std::memory_order_relaxed); }

// Splitting a projection shortens a step but costs extra CPU time to wake and
// join the helpers. Use them only while audio is waiting. Stream sets this on
// its own thread for the duration of a group.
inline thread_local bool catchingUp = false;

// Tests can pin 1, 2 or 4 workers. Zero selects the policy above.
inline std::atomic<int> requestedWorkers{0};

// Zero means that the fastest count has not been measured yet.
inline int projectionWorkers() {
    const int pinned = requestedWorkers.load(std::memory_order_relaxed);
    if (pinned) return pinned;
    return catchingUp ? workerCount() : 1;
}
#else
inline thread_local bool catchingUp = false;
#if defined(__linux__)
// A server shares its cores. ASR_THREADS sets the threads of each projection.
inline int workerCount() {
    static const int count = [] {
        const char* value = std::getenv("ASR_THREADS");
        return value ? std::clamp(std::atoi(value), 1, 8) : 4;
    }();
    return count;
}
#else
inline int workerCount() { return 4; }
#endif
inline int projectionWorkers() { return workerCount(); }
#endif

} // namespace asr
