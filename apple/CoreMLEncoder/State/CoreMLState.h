#pragma once
#include "CoreMLEngine.h"
#include "Step.h"
#include "streaming.h"

#include <memory>

// The first encoder blocks as one Core ML model that keeps their attention
// history in Core ML state. One prediction for each 160 ms group. Public API
// only, macOS 15 or iOS 18. Nothing here falls back to the CPU engine.
class CoreMLState final : public asr::EncoderGroup, public CoreMLEngine {
public:
    // How a new utterance forgets the last one. fresh takes a new state, with
    // zeros. masked keeps the memory and hides every old row until it is
    // overwritten, which must give the same results. After any failure both take
    // a new state, and the utterance that failed cannot go on. A wrong position
    // throws BadEncoderPosition and a bad input BadEncoderInput, both before any
    // prediction.
    enum class Reset { fresh, masked };

    CoreMLState(const std::string& compiledFolder, Units units, const std::vector<std::string>& sources,
                const asr::Model& model, Reset reset, const Step& step = {});
    ~CoreMLState() override;

    void run(asr::Matrix& x, int previous) override;
    int blocks() const; // Blocks 0 to blocks() - 1 are in the model.
    int rows() const;   // Length of the history, 25 rows a second.
    // Read back from the loaded model: "cpu", "ane", "all" or "gpu". This is what
    // Core ML may use, not what it used.
    std::string allowedUnits() const;

    const std::vector<double>& loadMs() const override;
    const std::string& settings() const override;
    const std::string& lastError() const override;
    Stats takeStats() override;
    uint64_t predictionsPerGroup() const override { return 1; }

private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};

double compileState(const std::string& packages, const std::string& output, const Step& step = {}); // Milliseconds.
std::string planState(const std::string& compiledFolder, Units units);
