#pragma once
#include "Benchmark.h"
#include "CoreMLState.h"

// What a run really loaded. Empty until then.
struct StateInfo {
    bool loaded = false;
    int blocks = 0, rows = 0;
    CoreMLState::Reset reset = CoreMLState::Reset::fresh;
    std::string allowedUnits; // Read back from the model.
    CoreMLState::Layout layout;
};
NSDictionary* describe(const StateInfo& info);

// The stateful encoder for runBenchmark. The command line tool and the lab app
// use the same one. It holds copies of its settings. Only the benchmark keeps the
// loaded state alive, because the state refers to the speech model there.
struct StateEngine {
    CustomEngine engine;
    std::shared_ptr<const StateInfo> info;
};

// route is "cpu", "ane", "all" or "gpu". If rows is not zero, a model with
// another history length is refused.
StateEngine stateEngine(const std::string& compiled, const std::string& route, CoreMLState::Reset reset, int rows = 0);

// Throws if the model was loaded for other compute units than the route names.
void requireUnits(const CoreMLState& state, const std::string& route);
