#pragma once
#include <functional>

// Reports a phase and how much of it is done, from 0 to 1, on the calling
// thread. It may throw to stop the work, which then cleans up and passes the
// exception on.
using Step = std::function<void(const char* phase, double fraction)>;
