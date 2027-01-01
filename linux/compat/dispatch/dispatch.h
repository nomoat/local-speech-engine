#pragma once
#include <cstddef>
#define DISPATCH_APPLY_AUTO 0
inline void dispatch_apply_f(size_t n, int, void* context, void (*work)(void*, size_t)) {
#pragma omp parallel for schedule(static, 1) num_threads(int(n))
    for (size_t i = 0; i < n; ++i) work(context, i);
}
