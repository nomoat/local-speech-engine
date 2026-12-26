// Force-included. Names that profile.h takes from Darwin.
#pragma once
#include <cstdint>
#include <cstddef>
#include <time.h>
#define CLOCK_UPTIME_RAW CLOCK_MONOTONIC
inline uint64_t clock_gettime_nsec_np(clockid_t c) {
    timespec t;
    clock_gettime(c, &t);
    return uint64_t(t.tv_sec) * 1000000000u + uint64_t(t.tv_nsec);
}
