#include "CoreMLState.h"
#include "CoreMLSupport.h"

#include <algorithm>
#include <utility>

using namespace coreml;

namespace {

constexpr int kPairs = 55;
constexpr int kPositions = 8192; // Rows of the rotary table: cosines, then sines.
constexpr __fp16 kHidden = -32768;

int integer(NSDictionary* manifest, NSString* key, int low, int high) {
    NSNumber* value = manifest[key];
    if (![value isKindOfClass:NSNumber.class] || value.doubleValue != value.intValue || value.intValue < low || value.intValue > high)
        throw std::runtime_error(std::string("the manifest has no valid ") + key.UTF8String);
    return value.intValue;
}

NSDictionary* stateManifest(const std::string& folder) {
    NSDictionary* manifest = readManifest(folder, 1);
    if (![manifest[@"kind"] isEqual:@"state"]) throw std::runtime_error("this is not a stateful export");
    return manifest;
}

MLMultiArray* position() {
    NSError* error = nil;
    MLMultiArray* result = [[MLMultiArray alloc] initWithShape:@[ @4 ] dataType:MLMultiArrayDataTypeInt32 error:&error];
    if (!result) throw std::runtime_error("cannot allocate a position: " + text(error));
    for (int i = 0; i < 4; ++i) result[i] = @0;
    return result;
}

} // namespace

struct CoreMLState::Impl {
    const asr::Model& source;
    const Reset reset;
    const int blocks, rows;
    const bool slice;
    Buffer input{asr::kAcoustic}, output{asr::kAcoustic};
    Buffer cosines{kRows, kPairs, @[ @1, @1, @(kPairs), @(kRows) ]}, sines{kRows, kPairs, @[ @1, @1, @(kPairs), @(kRows) ]};
    Buffer mask;
    MLMultiArray *begin = position(), *end = position();
    MLModel* model = nil;
    MLState* state = nil;
    id<MLFeatureProvider> features = nil;
    MLPredictionOptions* options = [MLPredictionOptions new];
    // Rows in the state, or -1 before the first group, after a failure and while a group runs.
    int held = -1;
    std::vector<double> loadMs;
    std::string settings, error;
    Stats stats;

    Impl(const asr::Model& m, Reset r, NSDictionary* manifest)
        : source(m), reset(r), blocks(integer(manifest, @"blocks", 1, 24)), rows(integer(manifest, @"rows", 64, asr::AcousticState::kRows)),
          slice([manifest[@"settings"][@"cache"] isEqual:@"slice"]), mask(rows, 1, @[ @1, @1, @1, @(rows) ]) {
        if (!slice && ![manifest[@"settings"][@"cache"] isEqual:@"shift"]) throw std::runtime_error("the manifest has no valid cache");
    }

    void load(const std::string& folder, Units units) {
        const auto start = Clock::now();
        model = loadModel(folder, "encoder", units);
        loadMs.push_back(since(start));
        checkShapes(model.modelDescription);
        NSMutableDictionary* values = [@{
            @"x" : value(input), @"cosines" : value(cosines), @"sines" : value(sines), @"mask" : value(mask)
        } mutableCopy];
        if (slice) {
            values[@"begin"] = [MLFeatureValue featureValueWithMultiArray:begin];
            values[@"end"] = [MLFeatureValue featureValueWithMultiArray:end];
        }
        NSError* failure = nil;
        features = [[MLDictionaryFeatureProvider alloc] initWithDictionary:values error:&failure];
        if (!features) throw std::runtime_error("cannot bind the inputs: " + text(failure));
        options.outputBackings = @{@"x_out" : output.array};
    }

    // The model must be what its manifest says.
    void checkShapes(MLModelDescription* description) const {
        bool ok = [description.inputDescriptionsByName[@"mask"].multiArrayConstraint.shape isEqual:@[ @1, @1, @1, @(rows) ]] &&
                  description.stateDescriptionsByName.count == size_t(2 * blocks);
        for (int i = 0; i < blocks; ++i) {
            const auto matches = [&](NSString* name, int width) {
                MLFeatureDescription* state = description.stateDescriptionsByName[[NSString stringWithFormat:@"%@_%02d", name, i]];
                return bool([state.stateConstraint.bufferShape isEqual:@[ @1, @8, @(width), @(rows) ]]);
            };
            ok = ok && matches(@"keys", 2 * kPairs) && matches(@"values", 128);
        }
        if (!ok) throw std::runtime_error("the model does not have the shapes in its manifest");
    }

    // usable is false before the first utterance and after any failure.
    void startUtterance(bool usable) {
        if (reset == Reset::fresh || !state || !usable) {
            const auto start = Clock::now();
            state = nil; // Release first. A state can take more than 100 MiB.
            state = [model newState];
            if (!state) throw std::runtime_error("cannot create a Core ML state");
            ++stats.states;
            stats.stateMs += since(start);
        }
        mask.edit([&](uint8_t* base, size_t) { std::fill_n(reinterpret_cast<__fp16*>(base), rows, kHidden); });
    }

    void prepare(const asr::Matrix& x, int previous) {
        input.write(x);
        const auto rotary = [&](Buffer& buffer, const float* table) {
            buffer.edit([&](uint8_t* base, size_t stride) {
                for (int pair = 0; pair < kPairs; ++pair)
                    for (int i = 0; i < kRows; ++i)
                        reinterpret_cast<__fp16*>(base + size_t(pair) * stride)[i] = __fp16(table[(previous + i) * kPairs + pair]);
            });
        };
        rotary(cosines, source.rotary);
        rotary(sines, source.rotary + kPositions * kPairs);
        // slice keeps row i at place i. shift keeps the newest row at the end.
        const int visible = slice ? previous : rows - previous - kRows;
        mask.edit([&](uint8_t* base, size_t) { std::fill_n(reinterpret_cast<__fp16*>(base) + visible, kRows, __fp16(0)); });
        begin[3] = @(previous); // The other places are ignored by the graph.
        end[3] = @(previous + kRows);
    }

    void predict() {
        NSError* failure = nil;
        id<MLFeatureProvider> result = nil;
        std::string reason;
        const auto start = Clock::now();
        ++stats.attempts;
        @try {
            result = [model predictionFromFeatures:features usingState:state options:options error:&failure];
        } @catch (NSException* exception) {
            reason = exception.reason.UTF8String ?: "exception";
        }
        const double elapsed = since(start);
        if (!result) throw std::runtime_error("prediction failed: " + (reason.empty() ? text(failure) : reason));
        stats.predictMs += elapsed;
        stats.groupMs.push_back(float(elapsed));
        ++stats.predictions;
        MLMultiArray* array = [result featureValueForName:@"x_out"].multiArrayValue;
        if (!array) throw std::runtime_error("missing Core ML output x_out");
        if (array == output.array || (array.pixelBuffer && array.pixelBuffer == output.array.pixelBuffer)) return;
        ++stats.missedBackings;
        [array transferToMultiArray:output.array];
    }

    void run(asr::Matrix& x, int previous) {
        // From here on every failure, also one in startUtterance, leaves no
        // usable state. The next utterance then takes a new one. Without this,
        // the -1 of a failure could match a wrong position of -1.
        const int expected = std::exchange(held, -1);
        // Before anything uses the position: the rotary table and the mask trust it.
        if (previous < 0 || previous % kRows) throw BadEncoderPosition("the encoder got an invalid position: " + std::to_string(previous));
        if (previous > rows - kRows) throw BadEncoderPosition("the utterance is longer than the Core ML state");
        if (previous && previous != expected) throw BadEncoderPosition("the Core ML state does not have the complete history");
        if (previous == 0) startUtterance(expected >= 0);
        auto start = Clock::now();
        prepare(x, previous);
        stats.convertMs += since(start);
        predict();
        start = Clock::now();
        output.read(x);
        stats.convertMs += since(start);
        ++stats.groups;
        held = previous + kRows;
    }
};

CoreMLState::CoreMLState(const std::string& folder, Units units, const std::vector<std::string>& sources, const asr::Model& model,
                         Reset reset, const Step& step) {
    @autoreleasepool {
        if (step) step("load", 0);
        NSDictionary* manifest = stateManifest(folder);
        checkSources(manifest, sources);
        impl = std::make_unique<Impl>(model, reset, manifest);
        impl->settings = settingsText(manifest);
        impl->load(folder, units);
    }
}

CoreMLState::~CoreMLState() = default;

void CoreMLState::run(asr::Matrix& x, int previous) {
    @autoreleasepool {
        try {
            impl->run(x, previous);
        } catch (const std::exception& failure) {
            impl->error = failure.what();
            throw;
        }
    }
}

int CoreMLState::blocks() const { return impl->blocks; }
int CoreMLState::rows() const { return impl->rows; }
std::string CoreMLState::allowedUnits() const {
    switch (impl->model.configuration.computeUnits) {
    case MLComputeUnitsCPUOnly: return "cpu";
    case MLComputeUnitsCPUAndNeuralEngine: return "ane";
    case MLComputeUnitsAll: return "all";
    case MLComputeUnitsCPUAndGPU: return "gpu";
    }
    return "unknown";
}
const std::vector<double>& CoreMLState::loadMs() const { return impl->loadMs; }
const std::string& CoreMLState::settings() const { return impl->settings; }
const std::string& CoreMLState::lastError() const { return impl->error; }
CoreMLEngine::Stats CoreMLState::takeStats() { return std::exchange(impl->stats, {}); }

double compileState(const std::string& packages, const std::string& output, const Step& step) {
    @autoreleasepool {
        stateManifest(packages);
        return compileModels(packages, output, {"encoder"}, step).front();
    }
}

std::string planState(const std::string& folder, Units units) {
    @autoreleasepool {
        stateManifest(folder);
        return planModels(folder, {"encoder"}, units);
    }
}
