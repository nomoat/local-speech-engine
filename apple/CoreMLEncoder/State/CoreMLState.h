#pragma once
#include "CoreMLEngine.h"
#include "Step.h"
#include "streaming.h"

#include <memory>

// The first encoder blocks as one Core ML model, with one prediction for each
// 160 ms group. The manifest of the model says where the attention history is.
// "slice" and "shift" keep it in Core ML state. With "append" this class owns
// it: the model reads it as inputs and returns only the four new rows, which
// are then added here. Public API only, macOS 15 or iOS 18. Nothing here falls
// back to the CPU engine.
class CoreMLState final : public asr::EncoderGroup, public CoreMLEngine {
public:
    // How a new utterance forgets the last one. fresh takes a new state, with
    // zeros. masked keeps the memory and hides every old row until it is
    // overwritten, which must give the same results. After a failure both take a
    // new state. With "append", fresh sets the used rows to zero, masked hides
    // them, and a failure sets all rows to zero. A hidden row still enters the
    // products, so it must be finite: only checked rows are ever added.
    enum class Reset { fresh, masked };

    // What was loaded, for reports.
    struct Layout {
        std::string cache; // "slice", "shift" or "append".
        // Only for "append": the memory of the history, with the padding of its
        // rows, and the bytes of one padded row there and in the output.
        int64_t appHistoryBytes = 0;
        int historyBytesPerRow = 0, newRowsBytesPerRow = 0;
    };

    CoreMLState(const std::string& compiledFolder, Units units, const std::vector<std::string>& sources,
                const asr::Model& model, Reset reset, const Step& step = {});
    ~CoreMLState() override;

    void run(asr::Matrix& x, int previous) override;
    int blocks() const; // Blocks 0 to blocks() - 1 are in the model.
    int rows() const;   // Length of the history, 25 rows a second.
    // Read back from the loaded model: "cpu", "ane", "all" or "gpu". This is what
    // Core ML may use, not what it used.
    std::string allowedUnits() const;
    Layout layout() const;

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
