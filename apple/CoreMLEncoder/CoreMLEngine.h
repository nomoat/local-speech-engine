#pragma once
#include <cstdint>
#include <string>
#include <vector>

// The compute units that Core ML may use. They do not show what it used.
enum class Units { cpuOnly, cpuAndNeuralEngine, all, cpuAndGPU };

// What the benchmark needs to know about an encoder that uses Core ML.
struct CoreMLEngine {
    struct Stats {
        uint64_t groups = 0, predictions = 0;
        // Outputs that Core ML returned in its own memory, which then cost a copy.
        uint64_t missedBackings = 0;
        double predictMs = 0, convertMs = 0;
        // New Core ML states, for encoders that keep history there.
        uint64_t states = 0;
        double stateMs = 0;
        // For each group, the time inside its predictions.
        std::vector<float> groupMs;
    };
    virtual ~CoreMLEngine() = default;
    // One entry for each model. The first load on a device can include work by
    // the system to specialize it.
    virtual const std::vector<double>& loadMs() const = 0;
    virtual const std::string& settings() const = 0; // From the manifest.
    virtual const std::string& lastError() const = 0;
    virtual Stats takeStats() = 0; // Returns the counters and clears them.
    virtual uint64_t predictionsPerGroup() const = 0;
};
