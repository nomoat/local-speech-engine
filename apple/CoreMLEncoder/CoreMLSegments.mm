#include "CoreMLSegments.h"
#include "StagedFolder.h"

#import <CoreML/CoreML.h>
#import <CoreVideo/CoreVideo.h>
#import <Foundation/Foundation.h>
#include <TargetConditionals.h>
#include <arm_neon.h>

#include <chrono>
#include <cmath>
#include <map>
#include <stdexcept>

namespace {

using Clock = std::chrono::steady_clock;
constexpr int kSegments = asr::EncoderSegments::kCount;
constexpr int kRows = 4;

double since(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

std::string text(NSError* error) {
    if (!error) return "unknown error";
    std::string result = error.localizedDescription.UTF8String ?: "";
    if (NSError* cause = error.userInfo[NSUnderlyingErrorKey])
        result += std::string(" / ") + (cause.localizedDescription.UTF8String ?: "");
    return result;
}

std::string segmentName(int index) {
    char name[16];
    snprintf(name, sizeof(name), "segment_%02d", index);
    return name;
}

NSURL* fileURL(const std::string& path) { return [NSURL fileURLWithPath:@(path.c_str())]; }

MLModelConfiguration* configuration(Units units) {
    auto* result = [MLModelConfiguration new];
    switch (units) {
    case Units::cpuOnly: result.computeUnits = MLComputeUnitsCPUOnly; break;
    case Units::cpuAndNeuralEngine: result.computeUnits = MLComputeUnitsCPUAndNeuralEngine; break;
    case Units::all: result.computeUnits = MLComputeUnitsAll; break;
    case Units::cpuAndGPU: result.computeUnits = MLComputeUnitsCPUAndGPU; break;
    }
    return result;
}

NSDictionary* readManifest(const std::string& folder) {
    NSData* data = [NSData dataWithContentsOfURL:fileURL(folder + "/manifest.json")];
    if (!data) throw std::runtime_error("missing manifest.json in " + folder);
    NSError* error = nil;
    id value = [NSJSONSerialization JSONObjectWithData:data options:0 error:&error];
    if (![value isKindOfClass:NSDictionary.class]) throw std::runtime_error("unreadable manifest: " + text(error));
    NSDictionary* manifest = value;
    if (![manifest[@"schema"] isEqual:@1] || ![manifest[@"segments"] isEqual:@(kSegments)])
        throw std::runtime_error("unsupported manifest");
    for (NSString* field in @[ @"settings", @"sources" ]) {
        NSDictionary* values = manifest[field];
        if (![values isKindOfClass:NSDictionary.class] || !values.count)
            throw std::runtime_error(std::string("the manifest has no valid ") + field.UTF8String);
        for (NSString* key in values) {
            if (![values[key] isKindOfClass:NSString.class])
                throw std::runtime_error(std::string("the manifest has a value that is not text: ") + field.UTF8String + "." + (key.UTF8String ?: "?"));
        }
    }
    return manifest;
}

// A 1 x C x 1 x 4 Float16 array on an IOSurface. The four time steps are one
// padded row for each channel, so Core ML can use the memory in place.
class Buffer {
    CVPixelBufferRef pixels = nullptr;

public:
    const int channels;
    MLMultiArray* array = nil;

    explicit Buffer(int count) : channels(count) {
        NSDictionary* attributes = @{(id)kCVPixelBufferIOSurfacePropertiesKey : @{}};
        const auto status = CVPixelBufferCreate(kCFAllocatorDefault, kRows, size_t(count), kCVPixelFormatType_OneComponent16Half,
                                                (__bridge CFDictionaryRef)attributes, &pixels);
        if (status != kCVReturnSuccess) throw std::runtime_error("cannot allocate a Core ML buffer");
        array = [[MLMultiArray alloc] initWithPixelBuffer:pixels shape:@[ @1, @(count), @1, @(kRows) ]];
    }
    ~Buffer() {
        array = nil;
        CVPixelBufferRelease(pixels);
    }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;

    // The engine keeps one row for each time step.
    void write(const asr::Matrix& x) {
        check(x);
        const Lock lock(pixels, 0);
        for (int c = 0; c < channels; c += 4) {
            const float32x4_t row[4] = {vld1q_f32(x[0] + c), vld1q_f32(x[1] + c), vld1q_f32(x[2] + c), vld1q_f32(x[3] + c)};
            float32x4_t column[4];
            transpose(row, column);
            for (int i = 0; i < 4; ++i)
                vst1_u8(lock.base + size_t(c + i) * lock.stride, vreinterpret_u8_f16(vcvt_f16_f32(column[i])));
        }
    }
    void read(asr::Matrix& x) const {
        check(x);
        const Lock lock(pixels, kCVPixelBufferLock_ReadOnly);
        auto finite = vdupq_n_f32(0);
        for (int c = 0; c < channels; c += 4) {
            float32x4_t column[4], row[4];
            for (int i = 0; i < 4; ++i) {
                column[i] = vcvt_f32_f16(vreinterpret_f16_u8(vld1_u8(lock.base + size_t(c + i) * lock.stride)));
                // Stays zero unless a value is infinite or not a number.
                finite = vfmaq_n_f32(finite, column[i], 0.f);
            }
            transpose(column, row);
            for (int i = 0; i < 4; ++i) vst1q_f32(x[i] + c, row[i]);
        }
        if (!(vaddvq_f32(finite) == 0)) throw std::runtime_error("Core ML output is not finite");
    }

private:
    struct Lock {
        CVPixelBufferRef target;
        CVOptionFlags flags;
        uint8_t* base;
        size_t stride;
        Lock(CVPixelBufferRef p, CVOptionFlags f) : target(p), flags(f) {
            if (CVPixelBufferLockBaseAddress(p, f) != kCVReturnSuccess) throw std::runtime_error("cannot lock a Core ML buffer");
            base = static_cast<uint8_t*>(CVPixelBufferGetBaseAddress(p));
            stride = CVPixelBufferGetBytesPerRow(p);
        }
        ~Lock() { CVPixelBufferUnlockBaseAddress(target, flags); }
        Lock(const Lock&) = delete;
        Lock& operator=(const Lock&) = delete;
    };
    void check(const asr::Matrix& x) const {
        if (x.rows != kRows || x.cols != channels || channels % 4) throw std::logic_error("wrong segment shape");
    }
    static void transpose(const float32x4_t (&in)[4], float32x4_t (&out)[4]) {
        const auto a = vzip1q_f32(in[0], in[2]), b = vzip2q_f32(in[0], in[2]);
        const auto c = vzip1q_f32(in[1], in[3]), d = vzip2q_f32(in[1], in[3]);
        out[0] = vzip1q_f32(a, c);
        out[1] = vzip2q_f32(a, c);
        out[2] = vzip1q_f32(b, d);
        out[3] = vzip2q_f32(b, d);
    }
};

MLFeatureValue* value(const Buffer& buffer) { return [MLFeatureValue featureValueWithMultiArray:buffer.array]; }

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
        NSDictionary* manifest = readManifest(folder);
        NSDictionary* expected = manifest[@"sources"];
        for (const auto& source : sources) {
            const auto split = source.find(':');
            NSString* digest = expected[@(source.substr(0, split).c_str())];
            if (![digest isEqual:@(source.substr(split + 1).c_str())])
                throw std::runtime_error("the Core ML models were exported from different data: " + source.substr(0, split));
        }
        NSData* settings = [NSJSONSerialization dataWithJSONObject:manifest[@"settings"] options:NSJSONWritingSortedKeys error:nil];
        if (!settings) throw std::runtime_error("cannot read the manifest settings");
        impl->settings.assign(static_cast<const char*>(settings.bytes), settings.length);
        auto& m = *impl;
        for (int i = 0; i < kSegments; ++i) {
            if (step) step("load", double(i) / kSegments);
            const auto start = Clock::now();
            NSError* error = nil;
            MLModel* model = [MLModel modelWithContentsOfURL:fileURL(folder + "/" + segmentName(i) + ".mlmodelc")
                                               configuration:configuration(units) error:&error];
            if (!model) throw std::runtime_error("cannot load " + segmentName(i) + ": " + text(error));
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
#if TARGET_OS_IPHONE
        if (NSThread.isMainThread) throw std::runtime_error("compile packages on a background thread");
#endif
        readManifest(packages);
        StagedFolder folder(output);
        NSFileManager* files = NSFileManager.defaultManager;
        std::vector<double> times;
        for (int i = 0; i < kSegments; ++i) {
            if (step) step("compile", double(i) / kSegments);
            @autoreleasepool {
                __block NSURL* compiled = nil;
                __block NSError* failure = nil;
                const auto done = dispatch_semaphore_create(0);
                const auto start = Clock::now();
                [MLModel compileModelAtURL:fileURL(packages + "/" + segmentName(i) + ".mlpackage")
                         completionHandler:^(NSURL* url, NSError* reason) {
                             compiled = url;
                             failure = reason;
                             dispatch_semaphore_signal(done);
                         }];
                dispatch_semaphore_wait(done, DISPATCH_TIME_FOREVER);
                if (!compiled) throw std::runtime_error("cannot compile " + segmentName(i) + ": " + text(failure));
                times.push_back(since(start));
                NSError* error = nil;
                if (![files moveItemAtURL:compiled toURL:fileURL(folder.path() + "/" + segmentName(i) + ".mlmodelc") error:&error]) {
                    [files removeItemAtURL:compiled error:nil];
                    throw std::runtime_error("cannot store " + segmentName(i) + ": " + text(error));
                }
            }
        }
        NSError* error = nil;
        if (![files copyItemAtURL:fileURL(packages + "/manifest.json") toURL:fileURL(folder.path() + "/manifest.json") error:&error])
            throw std::runtime_error("cannot copy the manifest: " + text(error));
        folder.commit();
        return times;
    }
}

namespace {

NSString* deviceName(id<MLComputeDeviceProtocol> device) {
    if ([device isKindOfClass:MLNeuralEngineComputeDevice.class]) return @"ANE";
    if ([device isKindOfClass:MLGPUComputeDevice.class]) return @"GPU";
    return [device isKindOfClass:MLCPUComputeDevice.class] ? @"CPU" : @"unknown";
}

void add(NSMutableDictionary* counts, NSString* key, double amount) {
    counts[key] = @([counts[key] doubleValue] + amount);
}

} // namespace

std::string computePlan(const std::string& folder, Units units) {
    @autoreleasepool {
        readManifest(folder);
        NSMutableArray* models = [NSMutableArray new];
        NSMutableDictionary *preferred = [NSMutableDictionary new], *cost = [NSMutableDictionary new];
        for (int i = 0; i < kSegments; ++i) {
            __block MLComputePlan* plan = nil;
            __block NSError* failure = nil;
            const auto done = dispatch_semaphore_create(0);
            [MLComputePlan loadContentsOfURL:fileURL(folder + "/" + segmentName(i) + ".mlmodelc")
                               configuration:configuration(units)
                           completionHandler:^(MLComputePlan* result, NSError* reason) {
                               plan = result;
                               failure = reason;
                               dispatch_semaphore_signal(done);
                           }];
            dispatch_semaphore_wait(done, DISPATCH_TIME_FOREVER);
            if (!plan) throw std::runtime_error("no compute plan for " + segmentName(i) + ": " + text(failure));
            MLModelStructureProgramFunction* function = plan.modelStructure.program.functions[@"main"];
            if (!function) throw std::runtime_error("no main function in " + segmentName(i));
            NSMutableArray* operations = [NSMutableArray new];
            for (MLModelStructureProgramOperation* operation in function.block.operations) {
                MLComputePlanDeviceUsage* usage = [plan computeDeviceUsageForMLProgramOperation:operation];
                if (!usage) continue; // Constants have no device.
                const double weight = [plan estimatedCostOfMLProgramOperation:operation].weight;
                NSString* device = deviceName(usage.preferredComputeDevice);
                NSMutableArray* supported = [NSMutableArray new];
                for (id<MLComputeDeviceProtocol> item in usage.supportedComputeDevices) [supported addObject:deviceName(item)];
                add(preferred, device, 1);
                add(cost, device, weight / kSegments);
                [operations addObject:@{
                    @"operator" : operation.operatorName,
                    @"output" : operation.outputs.firstObject.name ?: @"",
                    @"preferred" : device,
                    @"supported" : supported,
                    @"cost" : @(weight)
                }];
            }
            [models addObject:@{@"segment" : @(i), @"operations" : operations}];
        }
        NSDictionary* report = @{
            @"kind" : @"MLComputePlan prediction, not a measurement",
            @"preferredOperations" : preferred,
            @"meanEstimatedCostByPreferredDevice" : cost,
            @"models" : models
        };
        NSError* error = nil;
        NSData* data = [NSJSONSerialization dataWithJSONObject:report
                                                       options:NSJSONWritingPrettyPrinted | NSJSONWritingSortedKeys error:&error];
        if (!data) throw std::runtime_error("cannot write the plan: " + text(error));
        return {static_cast<const char*>(data.bytes), data.length};
    }
}
