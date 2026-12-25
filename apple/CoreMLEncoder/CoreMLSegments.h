#pragma once
#include "CoreMLEngine.h"
#include "Step.h"
#include "streaming.h"

#include <string>
#include <vector>

// The 25 encoder segments as Core ML models. Public API only. Needs macOS 15
// or iOS 18. A prediction that fails or returns a value that is not finite
// throws. Nothing here falls back to the CPU engine.
class CoreMLSegments final : public asr::EncoderSegments, public CoreMLEngine {
public:
    // Loads compiled models. The manifest must name these source files, given as
    // "name:sha256". Throws with the reason.
    CoreMLSegments(const std::string& compiledFolder, Units units, const std::vector<std::string>& sources,
                   const Step& step = {});
    ~CoreMLSegments() override;

    void begin(const asr::Matrix& x) override;
    void run(int segment, const asr::Matrix* attention, asr::Matrix* qkv) override;
    void end(asr::Matrix& x) override;

    const std::vector<double>& loadMs() const override;
    const std::string& settings() const override;
    const std::string& lastError() const override;
    Stats takeStats() override;
    uint64_t predictionsPerGroup() const override { return kCount; }

private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};

// Compiles every package on this machine and copies the manifest. The output
// must not exist and appears only when it is complete. Returns the time for each
// one in milliseconds. Blocks the caller, and refuses the main thread on iOS.
std::vector<double> compileSegments(const std::string& packages, const std::string& output, const Step& step = {});

// JSON with the devices that Core ML supports and prefers for each operation.
// This is a plan, not a record of what ran.
std::string computePlan(const std::string& compiledFolder, Units units);
