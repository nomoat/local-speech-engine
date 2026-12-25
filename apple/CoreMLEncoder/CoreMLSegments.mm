#include "CoreMLSegments.h"
#include "CoreMLSupport.h"

using namespace coreml;

namespace {

constexpr int kSegments = asr::EncoderSegments::kCount;
std::string segmentName(int index) {
    char name[16];
    snprintf(name, sizeof(name), "segment_%02d", index);
    return name;
}

std::vector<std::string> segmentNames() {
    std::vector<std::string> result;
    for (int i = 0; i < kSegments; ++i) result.push_back(segmentName(i));
    return result;
}

} // namespace

struct CoreMLSegments::Impl {
    // The residual alternates between two buffers and never leaves Core ML
    // memory inside a group.
    Buffer residual[2]{Buffer(asr::kAcoustic), Buffer(asr::kAcoustic)};
    Buffer attention{asr::kHidden}, qkv{3 * asr::kHidden};
    int current = 0;
    struct Segment {
        MLModel* model;
        id<MLFeatureProvider> input[2];
        MLPredictionOptions* options[2];
    };
    std::vector<Segment> segments;
    std::vector<double> loadMs;
    std::string settings, error;
    Stats stats;
    double groupMs = 0;

    void predict(int index) {
        auto& segment = segments.at(index);
        const int next = 1 - current;
        NSError* failure = nil;
        id<MLFeatureProvider> output = nil;
        std::string reason;
        const auto start = Clock::now();
        @try {
            output = [segment.model predictionFromFeatures:segment.input[current] options:segment.options[current] error:&failure];
        } @catch (NSException* exception) {
            reason = exception.reason.UTF8String ?: "exception";
        }
        const double elapsed = since(start);
        if (!output) throw std::runtime_error(segmentName(index) + " prediction failed: " + (reason.empty() ? text(failure) : reason));
        stats.predictMs += elapsed;
        groupMs += elapsed;
        ++stats.predictions;
        collect(output, @"x_out", residual[next]);
        if (index + 1 < kSegments) collect(output, @"qkv", qkv);
        current = next;
    }

    void collect(id<MLFeatureProvider> output, NSString* name, Buffer& backing) {
        MLMultiArray* result = [output featureValueForName:name].multiArrayValue;
        if (!result) throw std::runtime_error(std::string("missing Core ML output ") + name.UTF8String);
        if (result == backing.array || (result.pixelBuffer && result.pixelBuffer == backing.array.pixelBuffer)) return;
        ++stats.missedBackings;
        [result transferToMultiArray:backing.array];
    }

    template <typename Body> void guarded(Body body) {
        @autoreleasepool {
            try {
                body();
            } catch (const std::exception& failure) {
                error = failure.what();
                throw;
            }
        }
    }
};

CoreMLSegments::CoreMLSegments(const std::string& folder, Units units, const std::vector<std::string>& sources, const Step& step)
    : impl(std::make_unique<Impl>()) {
    @autoreleasepool {
        NSDictionary* manifest = readManifest(folder, kSegments);
        checkSources(manifest, sources);
        impl->settings = settingsText(manifest);
        auto& m = *impl;
        for (int i = 0; i < kSegments; ++i) {
            if (step) step("load", double(i) / kSegments);
            const auto start = Clock::now();
            NSError* error = nil;
            MLModel* model = loadModel(folder, segmentName(i), units);
            m.loadMs.push_back(since(start));
            Impl::Segment segment{model, {}, {}};
            for (int from = 0; from < 2; ++from) {
                NSMutableDictionary* input = [@{@"x" : value(m.residual[from])} mutableCopy];
                if (i) input[@"attention"] = value(m.attention);
                segment.input[from] = [[MLDictionaryFeatureProvider alloc] initWithDictionary:input error:&error];
                if (!segment.input[from]) throw std::runtime_error("cannot bind " + segmentName(i) + ": " + text(error));
                NSMutableDictionary* output = [@{@"x_out" : m.residual[1 - from].array} mutableCopy];
                if (i + 1 < kSegments) output[@"qkv"] = m.qkv.array;
                segment.options[from] = [MLPredictionOptions new];
                segment.options[from].outputBackings = output;
            }
            m.segments.push_back(segment);
        }
    }
}

CoreMLSegments::~CoreMLSegments() = default;

void CoreMLSegments::begin(const asr::Matrix& x) {
    impl->guarded([&] {
        const auto start = Clock::now();
        impl->current = 0;
        impl->groupMs = 0;
        impl->residual[0].write(x);
        impl->stats.convertMs += since(start);
    });
}

void CoreMLSegments::run(int segment, const asr::Matrix* attention, asr::Matrix* qkv) {
    impl->guarded([&] {
        auto start = Clock::now();
        if (attention) impl->attention.write(*attention);
        impl->stats.convertMs += since(start);
        impl->predict(segment);
        start = Clock::now();
        if (qkv) impl->qkv.read(*qkv);
        impl->stats.convertMs += since(start);
    });
}

void CoreMLSegments::end(asr::Matrix& x) {
    impl->guarded([&] {
        const auto start = Clock::now();
        impl->residual[impl->current].read(x);
        impl->stats.convertMs += since(start);
        impl->stats.groupMs.push_back(float(impl->groupMs));
        ++impl->stats.groups;
    });
}

const std::vector<double>& CoreMLSegments::loadMs() const { return impl->loadMs; }
const std::string& CoreMLSegments::settings() const { return impl->settings; }
const std::string& CoreMLSegments::lastError() const { return impl->error; }
CoreMLSegments::Stats CoreMLSegments::takeStats() { return std::exchange(impl->stats, {}); }

std::vector<double> compileSegments(const std::string& packages, const std::string& output, const Step& step) {
    @autoreleasepool {
        readManifest(packages, kSegments);
        return compileModels(packages, output, segmentNames(), step);
    }
}

std::string computePlan(const std::string& folder, Units units) {
    @autoreleasepool {
        readManifest(folder, kSegments);
        return planModels(folder, segmentNames(), units);
    }
}
