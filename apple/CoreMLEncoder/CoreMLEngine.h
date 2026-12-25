#pragma once
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

// The compute units that Core ML may use. They do not show what it used.
enum class Units { cpuOnly, cpuAndNeuralEngine, all, cpuAndGPU };

// Refusals of an encoder before it asks Core ML for anything. Other failures,
// such as a prediction that fails, are plain std::runtime_error.
struct BadEncoderInput : std::runtime_error { // Not finite, or too large for Float16.
    using std::runtime_error::runtime_error;
};
struct BadEncoderPosition : std::runtime_error { // Outside the history, or not its next group.
    using std::runtime_error::runtime_error;
};

// What the benchmark needs to know about an encoder that uses Core ML.
struct CoreMLEngine {
    struct Stats {
        uint64_t groups = 0, predictions = 0;
        // Predictions that were asked of Core ML, also those that failed. Zero if
        // an encoder does not count them.
        uint64_t attempts = 0;
        // Outputs that Core ML returned in its own memory, which then cost a copy.
        uint64_t missedBackings = 0;
        double predictMs = 0, convertMs = 0;
        // New Core ML states, for encoders that keep history there.
        uint64_t states = 0;
        double stateMs = 0;
        // For each group, the time inside its predictions.
        std::vector<float> groupMs;
        // For each group, what the encoder did for it on the calling thread:
        // conversions, predictions and copies. Not a new state or clearing the
        // history at the start of an utterance, which stateMs and clearMs have.
        // Empty if an encoder does not measure it.
        std::vector<float> runMs;
        // CPU time of the calling thread, inside the predictions and in the
        // conversions around them. Work on other threads is not in it.
        double predictCallerCPUMs = 0, convertCallerCPUMs = 0;
        // For a history that the app owns: adding the new rows, and clearing it.
        double appendMs = 0, appendCallerCPUMs = 0, clearMs = 0;
        uint64_t clears = 0;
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
