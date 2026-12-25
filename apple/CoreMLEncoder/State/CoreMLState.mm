#include "CoreMLState.h"
#include "CoreMLSupport.h"

#include <algorithm>
#include <cstring>
#include <utility>

using namespace coreml;

namespace {

constexpr int kPairs = 55;
constexpr int kHeads = 8, kKeyWidth = 2 * kPairs, kValueWidth = 128;
constexpr int kPositions = 8192; // Rows of the rotary table: cosines, then sines.
constexpr __fp16 kHidden = -32768;

// Where the history is. slice and shift keep it in Core ML state.
enum class Cache { slice, shift, append };

Cache cacheOf(NSDictionary* manifest) {
    NSString* name = manifest[@"settings"][@"cache"];
    if ([name isEqual:@"slice"]) return Cache::slice;
    if ([name isEqual:@"shift"]) return Cache::shift;
    if ([name isEqual:@"append"]) return Cache::append;
    throw std::runtime_error("the manifest has no valid cache");
}

const char* nameOf(Cache cache) { return cache == Cache::slice ? "slice" : cache == Cache::shift ? "shift" : "append"; }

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

NSArray<NSNumber*>* historyShape(int width, int columns) { return @[ @1, @(kHeads), @(width), @(columns) ]; }

// False if one of four Float16 values is infinite or not a number: all five
// bits of its exponent are then set.
bool finite(uint64_t four) {
    const uint64_t unset = ~four & 0x7C007C007C007C00ull;
    return (unset & 0xFFFFull) && (unset & 0xFFFFull << 16) && (unset & 0xFFFFull << 32) && (unset & 0xFFFFull << 48);
}
static_assert(kRows * sizeof(__fp16) == sizeof(uint64_t));

// Wall and thread CPU time since the last call.
struct Span {
    Clock::time_point wall = Clock::now();
    double cpu = threadCPUMs();
    void addTo(double& wallMs, double& cpuMs) {
        const auto now = Clock::now();
        const double used = threadCPUMs();
        wallMs += std::chrono::duration<double, std::milli>(now - wall).count();
        cpuMs += used - cpu;
        wall = now;
        cpu = used;
    }
};

// Keys or values of every block, for a model that takes them as inputs. Row i
// of the utterance is column i, for each head and each value in it. Core ML
// reads this memory where it is. Only add and clear write to it, so every value
// here is zero or a checked row.
struct History {
    std::vector<std::unique_ptr<Buffer>> blocks;
    Buffer fresh; // The output: four new rows of each block, block i in columns 4 i to 4 i + 3.

    History(int width, int count, int rows) : fresh(kRows * count, kHeads * width, historyShape(width, kRows * count)) {
        for (int i = 0; i < count; ++i) blocks.push_back(std::make_unique<Buffer>(rows, kHeads * width, historyShape(width, rows)));
    }

    void clear(int columns) {
        for (auto& block : blocks) {
            const int lines = block->channels;
            block->edit([&](uint8_t* base, size_t stride) {
                for (int line = 0; line < lines; ++line) std::memset(base + size_t(line) * stride, 0, size_t(columns) * sizeof(__fp16));
            });
        }
    }

    // Copies the new rows of every block to column `at`: eight bytes for each
    // line, never the history itself. Returns false if a value is not finite.
    // The history is then not usable until it is cleared.
    bool add(int at) {
        bool ok = true;
        const int lines = fresh.channels;
        fresh.inspect([&](const uint8_t* from, size_t fromStride) {
            for (size_t block = 0; block < blocks.size(); ++block) {
                const uint8_t* source = from + block * sizeof(uint64_t);
                blocks[block]->edit([&](uint8_t* to, size_t toStride) {
                    uint8_t* target = to + size_t(at) * sizeof(__fp16);
                    for (int line = 0; line < lines; ++line) {
                        uint64_t four;
                        std::memcpy(&four, source + size_t(line) * fromStride, sizeof(four));
                        ok = ok && finite(four);
                        std::memcpy(target + size_t(line) * toStride, &four, sizeof(four));
                    }
                });
            }
        });
        return ok;
    }

    int64_t bytes() const {
        int64_t total = 0;
        for (const auto& block : blocks) total += int64_t(block->bytes());
        return total;
    }
};

} // namespace

struct CoreMLState::Impl {
    const asr::Model& source;
    const Reset reset;
    const int blocks, rows;
    const Cache cache;
    Buffer input{asr::kAcoustic}, output{asr::kAcoustic};
    Buffer cosines{kRows, kPairs, @[ @1, @1, @(kPairs), @(kRows) ]}, sines{kRows, kPairs, @[ @1, @1, @(kPairs), @(kRows) ]};
    Buffer mask;
    MLMultiArray *begin = position(), *end = position();
    std::unique_ptr<History> keys, values; // Only with append.
    MLModel* model = nil;
    MLState* state = nil; // Never with append.
    id<MLFeatureProvider> features = nil;
    MLPredictionOptions* options = [MLPredictionOptions new];
    // Rows in the history, or -1 after a failure or while a prediction runs.
    int held = -1;
    // With append: the columns that can hold rows of earlier utterances.
    int used = 0;
    std::vector<double> loadMs;
    std::string settings, error;
    Stats stats;

    Impl(const asr::Model& m, Reset r, NSDictionary* manifest)
        : source(m), reset(r), blocks(integer(manifest, @"blocks", 1, 24)), rows(integer(manifest, @"rows", 64, asr::AcousticState::kRows)),
          cache(cacheOf(manifest)), mask(rows, 1, @[ @1, @1, @1, @(rows) ]) {
        if (cache != Cache::append) return;
        keys = std::make_unique<History>(kKeyWidth, blocks, rows);
        values = std::make_unique<History>(kValueWidth, blocks, rows);
    }

    static NSString* blockName(NSString* kind, int block) { return [NSString stringWithFormat:@"%@_%02d", kind, block]; }

    void load(const std::string& folder, Units units) {
        const auto start = Clock::now();
        model = loadModel(folder, "encoder", units);
        loadMs.push_back(since(start));
        checkShapes(model.modelDescription);
        NSMutableDictionary* inputs = [@{
            @"x" : value(input), @"cosines" : value(cosines), @"sines" : value(sines), @"mask" : value(mask)
        } mutableCopy];
        NSMutableDictionary* backings = [@{@"x_out" : output.array} mutableCopy];
        if (cache == Cache::slice) {
            inputs[@"begin"] = [MLFeatureValue featureValueWithMultiArray:begin];
            inputs[@"end"] = [MLFeatureValue featureValueWithMultiArray:end];
        }
        if (cache == Cache::append) {
            for (int i = 0; i < blocks; ++i) {
                inputs[blockName(@"keys", i)] = value(*keys->blocks[size_t(i)]);
                inputs[blockName(@"values", i)] = value(*values->blocks[size_t(i)]);
            }
            backings[@"new_keys"] = keys->fresh.array;
            backings[@"new_values"] = values->fresh.array;
        }
        NSError* failure = nil;
        features = [[MLDictionaryFeatureProvider alloc] initWithDictionary:inputs error:&failure];
        if (!features) throw std::runtime_error("cannot bind the inputs: " + text(failure));
        options.outputBackings = backings;
    }

    // The model must be what its manifest says. A model of another kind is
    // refused here, before any prediction.
    void checkShapes(MLModelDescription* description) const {
        const auto input = [&](NSString* name, NSArray<NSNumber*>* shape, MLMultiArrayDataType type = MLMultiArrayDataTypeFloat16) {
            MLFeatureDescription* feature = description.inputDescriptionsByName[name];
            return feature.type == MLFeatureTypeMultiArray && [feature.multiArrayConstraint.shape isEqual:shape] &&
                   feature.multiArrayConstraint.dataType == type;
        };
        // Core ML does not always record the shape of an output. A wrong one is
        // refused, and take checks what a prediction really returns.
        const auto output = [&](NSString* name, NSArray<NSNumber*>* shape) {
            MLFeatureDescription* feature = description.outputDescriptionsByName[name];
            NSArray<NSNumber*>* found = feature.multiArrayConstraint.shape;
            return feature.type == MLFeatureTypeMultiArray && feature.multiArrayConstraint.dataType == MLMultiArrayDataTypeFloat16 &&
                   (!found.count || [found isEqual:shape]);
        };
        const bool append = cache == Cache::append;
        const size_t inputs = 4 + (cache == Cache::slice ? 2 : 0) + (append ? size_t(2 * blocks) : 0);
        NSArray<NSNumber*>* turn = @[ @1, @1, @(kPairs), @(kRows) ];
        bool ok = input(@"mask", @[ @1, @1, @1, @(rows) ]) && input(@"x", @[ @1, @(asr::kAcoustic), @1, @(kRows) ]) &&
                  input(@"cosines", turn) && input(@"sines", turn) &&
                  (cache != Cache::slice || (input(@"begin", @[ @4 ], MLMultiArrayDataTypeInt32) && input(@"end", @[ @4 ], MLMultiArrayDataTypeInt32))) &&
                  description.inputDescriptionsByName.count == inputs &&
                  description.stateDescriptionsByName.count == (append ? 0 : size_t(2 * blocks)) &&
                  description.outputDescriptionsByName.count == (append ? 3u : 1u) &&
                  output(@"x_out", @[ @1, @(asr::kAcoustic), @1, @(kRows) ]);
        if (append)
            ok = ok && output(@"new_keys", historyShape(kKeyWidth, kRows * blocks)) && output(@"new_values", historyShape(kValueWidth, kRows * blocks));
        for (int i = 0; i < blocks; ++i) {
            const auto matches = [&](NSString* kind, int width) {
                if (append) return bool(input(blockName(kind, i), historyShape(width, rows)));
                MLFeatureDescription* state = description.stateDescriptionsByName[blockName(kind, i)];
                return bool([state.stateConstraint.bufferShape isEqual:historyShape(width, rows)]);
            };
            ok = ok && matches(@"keys", kKeyWidth) && matches(@"values", kValueWidth);
        }
        if (!ok) throw std::runtime_error(std::string("the model does not have the shapes of a \"") + nameOf(cache) + "\" history in its manifest");
    }

    // usable is false before the first utterance and after any failure.
    void startUtterance(bool usable) {
        if (cache == Cache::append) {
            // Without a usable history, nothing is known about the memory. Old
            // rows that stay are complete and finite.
            const int columns = !usable ? rows : reset == Reset::fresh ? used : 0;
            if (columns) {
                const auto start = Clock::now();
                keys->clear(columns);
                values->clear(columns);
                used = 0;
                ++stats.clears;
                stats.clearMs += since(start);
            }
        } else if (reset == Reset::fresh || !state || !usable) {
            const auto start = Clock::now();
            state = nil; // Release first. A state can take more than 100 MiB.
            state = [model newState];
            if (!state) throw std::runtime_error("cannot create a Core ML state");
            ++stats.states;
            stats.stateMs += since(start);
        }
        mask.edit([&](uint8_t* base, size_t) { std::fill_n(reinterpret_cast<__fp16*>(base), rows, kHidden); });
    }

    // Makes the four rows that start at `previous` visible. slice and append keep
    // row i at place i. shift keeps the newest row at the end.
    void reveal(int previous) {
        const int place = cache == Cache::shift ? rows - previous - kRows : previous;
        mask.edit([&](uint8_t* base, size_t) { std::fill_n(reinterpret_cast<__fp16*>(base) + place, kRows, __fp16(0)); });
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
        // With a state, the model adds the new rows before it reads the history.
        // With append they are not in the history yet, and their places stay hidden.
        if (cache != Cache::append) reveal(previous);
        begin[3] = @(previous); // The other places are ignored by the graph.
        end[3] = @(previous + kRows);
    }

    id<MLFeatureProvider> predict() {
        NSError* failure = nil;
        id<MLFeatureProvider> result = nil;
        std::string reason;
        const auto start = Clock::now();
        const double cpu = threadCPUMs();
        ++stats.attempts;
        @try {
            result = state ? [model predictionFromFeatures:features usingState:state options:options error:&failure]
                           : [model predictionFromFeatures:features options:options error:&failure];
        } @catch (NSException* exception) {
            reason = exception.reason.UTF8String ?: "exception";
        }
        const double elapsed = since(start);
        if (!result) throw std::runtime_error("prediction failed: " + (reason.empty() ? text(failure) : reason));
        stats.predictMs += elapsed;
        stats.predictCallerCPUMs += threadCPUMs() - cpu;
        stats.groupMs.push_back(float(elapsed));
        ++stats.predictions;
        return result;
    }

    // Leaves an output in its buffer. Core ML can return it in its own memory,
    // with another layout. Then Core ML copies it, and the copy is counted.
    void take(id<MLFeatureProvider> result, NSString* name, Buffer& target) {
        MLMultiArray* array = [result featureValueForName:name].multiArrayValue;
        if (!array) throw std::runtime_error(std::string("missing Core ML output ") + name.UTF8String);
        if (array == target.array || (array.pixelBuffer && array.pixelBuffer == target.array.pixelBuffer)) return;
        if (array.dataType != MLMultiArrayDataTypeFloat16 || ![array.shape isEqual:target.array.shape])
            throw std::runtime_error(std::string("Core ML output ") + name.UTF8String + " has the type " + std::to_string(long(array.dataType)) +
                                     " and the shape " + [array.shape componentsJoinedByString:@" x "].UTF8String + ", not Float16 and " +
                                     [target.array.shape componentsJoinedByString:@" x "].UTF8String);
        ++stats.missedBackings;
        [array transferToMultiArray:target.array];
    }

    void run(asr::Matrix& x, int previous) {
        // From here on every failure, also one in startUtterance, leaves no
        // usable history. The next utterance then starts from an empty one.
        const int expected = std::exchange(held, -1);
        // Before anything uses the position: the rotary table and the mask trust it.
        if (previous < 0 || previous % kRows) throw BadEncoderPosition("the encoder got an invalid position: " + std::to_string(previous));
        if (previous > rows - kRows) throw BadEncoderPosition("the utterance is longer than the Core ML state");
        if (previous && previous != expected) throw BadEncoderPosition("the Core ML state does not have the complete history");
        // Not in runMs: a new state, or clearing the history. See stateMs and clearMs.
        if (previous == 0) startUtterance(expected >= 0);
        const auto start = Clock::now();
        Span span;
        prepare(x, previous);
        span.addTo(stats.convertMs, stats.convertCallerCPUMs);
        id<MLFeatureProvider> result = predict();
        span = {};
        take(result, @"x_out", output);
        output.read(x);
        span.addTo(stats.convertMs, stats.convertCallerCPUMs);
        if (cache == Cache::append) {
            take(result, @"new_keys", keys->fresh);
            take(result, @"new_values", values->fresh);
            used = std::max(used, previous + kRows);
            // Both, also after a bad value, so that the time of a group does not depend on it.
            const bool finiteKeys = keys->add(previous), finiteValues = values->add(previous);
            if (!finiteKeys || !finiteValues) throw std::runtime_error("the new rows of the history are not finite");
            reveal(previous);
            span.addTo(stats.appendMs, stats.appendCallerCPUMs);
        }
        stats.runMs.push_back(float(since(start)));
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
CoreMLState::Layout CoreMLState::layout() const {
    Layout result{nameOf(impl->cache)};
    if (impl->keys) {
        result.appHistoryBytes = impl->keys->bytes() + impl->values->bytes();
        result.historyBytesPerRow = int(impl->keys->blocks.front()->bytesPerRow());
        result.newRowsBytesPerRow = int(impl->keys->fresh.bytesPerRow());
    }
    return result;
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
