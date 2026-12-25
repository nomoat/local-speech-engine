#include "StateEngine.h"
#include "SegmentRecognizer.h"

#include <stdexcept>
#include <utility>

namespace {

constexpr int kBlocks = 24;

// Core ML runs its blocks and the CPU engine the others, if there are any.
struct Encoder final : asr::EncoderGroup {
    std::shared_ptr<CoreMLState> state;
    std::unique_ptr<asr::EncoderGroup> rest;

    Encoder(std::shared_ptr<CoreMLState> s, const asr::Model& model) : state(std::move(s)) {
        if (state->blocks() < kBlocks) rest = asr::nativeBlocks(model, state->blocks(), kBlocks);
    }
    void run(asr::Matrix& x, int previous) override {
        state->run(x, previous);
        if (rest) rest->run(x, previous);
    }
};

} // namespace

NSDictionary* describe(const StateInfo& info) {
    if (!info.loaded) return @{};
    const bool append = info.layout.cache == "append";
    NSMutableDictionary* result = [@{
        @"blocks" : @(info.blocks),
        @"historyRows" : @(info.rows),
        @"longestUtteranceSeconds" : @(info.rows / 25.), // With the padding at the end.
        // The values of the history. With append they are not Core ML state.
        @"stateBytes" : @(append ? 0 : int64_t(info.blocks) * 8 * (110 + 128) * info.rows * 2),
        @"cache" : @(info.layout.cache.c_str()),
        @"reset" : info.reset == CoreMLState::Reset::masked ? @"masked" : @"fresh",
        @"predictionsPerGroup" : @1,
        @"allowedUnits" : @(info.allowedUnits.c_str())
    } mutableCopy];
    if (append) {
        // Memory of this process, with the padding of each row.
        result[@"appHistoryBytes"] = @(info.layout.appHistoryBytes);
        result[@"historyBytesPerRow"] = @(info.layout.historyBytesPerRow);
        result[@"newRowsBytesPerRow"] = @(info.layout.newRowsBytesPerRow);
    }
    return result;
}

void requireUnits(const CoreMLState& state, const std::string& route) {
    const auto actual = state.allowedUnits();
    if (actual != route) throw std::runtime_error("the model was loaded for " + actual + ", not for " + route);
}

StateEngine stateEngine(const std::string& compiled, const std::string& route, CoreMLState::Reset reset, int rows) {
    const auto units = parseUnits(route);
    auto info = std::make_shared<StateInfo>();
    auto state = std::make_shared<std::weak_ptr<CoreMLState>>();
    CustomEngine engine;
    engine.load = [=](const LSTModel* model, const Step& step) {
        auto loaded = std::make_shared<CoreMLState>(compiled, units, dataSources(), segmentModel(model), reset, step);
        requireUnits(*loaded, route);
        if (rows && loaded->rows() != rows)
            throw std::runtime_error("the model keeps " + std::to_string(loaded->rows()) + " rows, not " + std::to_string(rows));
        *info = {true, loaded->blocks(), loaded->rows(), reset, loaded->allowedUnits(), loaded->layout()};
        *state = loaded;
        return loaded;
    };
    engine.open = [state](const LSTModel* model) {
        auto loaded = state->lock();
        if (!loaded) throw std::runtime_error("the Core ML state is not loaded");
        return openGroupRecognizer(model, std::make_shared<Encoder>(std::move(loaded), segmentModel(model)));
    };
    return {std::move(engine), std::move(info)};
}
