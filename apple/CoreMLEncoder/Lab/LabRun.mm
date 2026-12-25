#import "LabRun.h"

#include "Benchmark.h"
#include "PackageRestore.h"
#ifdef ASR_STATE_EXPERIMENT
#include "StateEngine.h"
#endif

#include <CommonCrypto/CommonDigest.h>
#include <sys/sysctl.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <stdexcept>

namespace {

using Clock = std::chrono::steady_clock;
constexpr size_t kTryOutSamples = 163840;
constexpr unsigned long long kMaxAudioBytes = 10 * 60 * 32000;

// Everything that depends on the ANE candidate of this build. The first part of
// the cache key keeps the caches apart.
#ifdef ASR_STATE_EXPERIMENT
NSString* const kBackend = @"state-800-masked";
NSString* const kCacheFormat = @"state-800-1";
constexpr auto kSupplement = SupplementKind::state;
// 32 s. The segmentation ends an utterance after 30 s, and six groups follow.
constexpr int kHistoryRows = 800;
void compileModels(const std::string& packages, const std::string& output, const Step& step) { compileState(packages, output, step); }
StateEngine candidate(const std::string& compiled) { return stateEngine(compiled, "ane", CoreMLState::Reset::masked, kHistoryRows); }
void loadModels(const std::string& compiled, const LSTModel* model, const Step& step) { candidate(compiled).engine.load(model, step); }
#else
NSString* const kBackend = @"segments-25";
NSString* const kCacheFormat = @"1";
constexpr auto kSupplement = SupplementKind::segments;
void compileModels(const std::string& packages, const std::string& output, const Step& step) { compileSegments(packages, output, step); }
void loadModels(const std::string& compiled, const LSTModel*, const Step& step) {
    const CoreMLSegments models(compiled, parseUnits("ane"), dataSources(), step);
}
#endif

struct Cancelled : std::runtime_error {
    Cancelled() : std::runtime_error("cancelled") {}
};

double since(Clock::time_point start) { return std::chrono::duration<double, std::milli>(Clock::now() - start).count(); }
void require(bool ok, const std::string& reason) {
    if (!ok) throw std::runtime_error(reason);
}

struct Stage {
    std::string phase;
    Clock::time_point reported = Clock::now();
};

// Stops a cancelled run at its next step. cancelled and stage must outlive the result.
Step reporter(const std::atomic<bool>& cancelled, Stage& stage, void (^progress)(NSString*, double)) {
    return [&cancelled, &stage, progress](const char* name, double fraction) {
        if (cancelled) throw Cancelled();
        // Keep the display out of the measurement: once a second at most.
        if (stage.phase == name && since(stage.reported) < 1000) return;
        stage.phase = name;
        stage.reported = Clock::now();
        progress(@(name), fraction);
    };
}

class Digest {
    CC_SHA256_CTX context;

public:
    Digest() { CC_SHA256_Init(&context); }
    void add(const void* data, size_t count) { CC_SHA256_Update(&context, data, CC_LONG(count)); }
    NSString* hex() {
        uint8_t value[CC_SHA256_DIGEST_LENGTH];
        CC_SHA256_Final(value, &context);
        NSMutableString* result = [NSMutableString new];
        for (uint8_t byte : value) [result appendFormat:@"%02x", byte];
        return result;
    }
};

// Names, sizes and content of every file below a folder.
NSString* folderDigest(NSString* folder) {
    NSFileManager* files = NSFileManager.defaultManager;
    NSArray<NSString*>* names = [[files subpathsOfDirectoryAtPath:folder error:nil] sortedArrayUsingSelector:@selector(compare:)];
    require(names.count > 0, "the model cache is empty");
    Digest digest;
    for (NSString* name in names) {
        @autoreleasepool {
            NSString* path = [folder stringByAppendingPathComponent:name];
            BOOL directory = NO;
            if ([files fileExistsAtPath:path isDirectory:&directory] && directory) continue;
            NSData* content = [NSData dataWithContentsOfFile:path options:NSDataReadingMappedIfSafe error:nil];
            require(content != nil, "cannot read the model cache");
            const uint64_t size = content.length;
            digest.add(name.UTF8String, strlen(name.UTF8String) + 1);
            digest.add(&size, sizeof(size));
            digest.add(content.bytes, content.length);
        }
    }
    return digest.hex();
}

NSString* textDigest(NSString* text) {
    Digest digest;
    digest.add(text.UTF8String, strlen(text.UTF8String));
    return digest.hex();
}

NSString* hardware() {
    char name[64] = {};
    size_t size = sizeof(name) - 1;
    return sysctlbyname("hw.machine", name, &size, nullptr, 0) == 0 ? @(name) : @"";
}

NSDictionary* environment() {
    NSProcessInfo* info = NSProcessInfo.processInfo;
    NSString* thermal = @"unknown";
    switch (info.thermalState) {
    case NSProcessInfoThermalStateNominal: thermal = @"nominal"; break;
    case NSProcessInfoThermalStateFair: thermal = @"fair"; break;
    case NSProcessInfoThermalStateSerious: thermal = @"serious"; break;
    case NSProcessInfoThermalStateCritical: thermal = @"critical"; break;
    }
    return @{@"thermalState" : thermal, @"lowPowerMode" : @(info.lowPowerModeEnabled)};
}

} // namespace

@implementation LabRun {
    NSString *_input, *_cache, *_audioSHA256, *_supplementSHA256;
    std::atomic<bool> _cancelled;
}

+ (NSString*)backend {
    return kBackend;
}

- (instancetype)initWithInput:(NSString*)input cache:(NSString*)cache audioSHA256:(NSString*)audio supplementSHA256:(NSString*)supplement {
    if ((self = [super init])) {
        _input = [input copy];
        _cache = [cache copy];
        _audioSHA256 = [audio copy];
        _supplementSHA256 = [supplement copy];
        _cancelled = false;
    }
    return self;
}

- (void)cancel {
    _cancelled = true;
}

- (NSString*)inputFile:(NSString*)name {
    return [_input stringByAppendingPathComponent:name];
}

- (NSArray<NSString*>*)missingFiles {
    NSMutableArray* result = [NSMutableArray new];
    const auto size = [&](NSString* name) {
        NSDictionary* attributes = [NSFileManager.defaultManager attributesOfItemAtPath:[self inputFile:name] error:nil];
        return [attributes.fileType isEqual:NSFileTypeRegular] ? attributes.fileSize : 0;
    };
    for (int i = 0; i < lst_file_count(); ++i) {
        if (size(@(lst_file(i)->name)) != (unsigned long long)lst_file(i)->bytes) [result addObject:@(lst_file(i)->name)];
    }
    const auto audio = size(@"input.pcm");
    if (!audio || audio % 2 || audio > kMaxAudioBytes) [result addObject:@"input.pcm"];
    const auto supplement = size(@"encoder.supplement");
    if (!supplement || supplement > (unsigned long long)kMaxSupplementBytes) [result addObject:@"encoder.supplement"];
    return result;
}

// Returns the compiled models. They are reused only if a finished preparation
// recorded them, for this supplement and system version, and they are unchanged.
// cache/<key>/compiled appears when it is complete, and prepared.json after it.
- (NSString*)prepare:(NSMutableDictionary*)report step:(const Step&)step {
    NSFileManager* files = NSFileManager.defaultManager;
    NSString* system = NSProcessInfo.processInfo.operatingSystemVersionString;
    NSString* key = [textDigest([NSString stringWithFormat:@"%@|%@|%@", kCacheFormat, _supplementSHA256, system]) substringToIndex:16];
    NSString* folder = [_cache stringByAppendingPathComponent:key];
    NSString* compiled = [folder stringByAppendingPathComponent:@"compiled"];
    NSString* receipt = [folder stringByAppendingPathComponent:@"prepared.json"];

    step("check", 0);
    const auto start = Clock::now();
    if (NSData* data = [NSData dataWithContentsOfFile:receipt]) {
        NSDictionary* previous = [NSJSONSerialization JSONObjectWithData:data options:0 error:nil];
        NSString* digest = nil;
        try {
            digest = folderDigest(compiled);
        } catch (const std::exception&) {
            // Missing or unreadable models are prepared again.
        }
        if (digest && [previous isKindOfClass:NSDictionary.class] && [previous[@"digest"] isEqual:digest]) {
            report[@"preparation"] = @{@"cached" : @YES, @"checkMs" : @(since(start)), @"original" : previous};
            return compiled;
        }
    }
    // Old versions, damaged caches and leftovers of a killed process.
    for (NSString* name in [files contentsOfDirectoryAtPath:_cache error:nil])
        [files removeItemAtPath:[_cache stringByAppendingPathComponent:name] error:nil];

    try {
        return [self prepareIn:folder compiled:compiled receipt:receipt report:report step:step];
    } catch (...) {
        // Do not keep the large intermediate files after a stop or a failure.
        [files removeItemAtPath:folder error:nil];
        throw;
    }
}

- (NSString*)prepareIn:(NSString*)folder
              compiled:(NSString*)compiled
               receipt:(NSString*)receipt
                report:(NSMutableDictionary*)report
                  step:(const Step&)step {
    NSFileManager* files = NSFileManager.defaultManager;
    const std::string packages = [folder stringByAppendingPathComponent:@"packages"].fileSystemRepresentation;
    auto start = Clock::now();
    const auto restored = restorePackages(_input.fileSystemRepresentation, [self inputFile:@"encoder.supplement"].fileSystemRepresentation,
                                          _supplementSHA256.UTF8String, packages, step, kSupplement);
    const double restoreMs = since(start);
    start = Clock::now();
    compileModels(packages, compiled.fileSystemRepresentation, step);
    const double compileMs = since(start);
    [files removeItemAtPath:@(packages.c_str()) error:nil];
    step("check", 0);
    NSDictionary* done = @{
        @"digest" : folderDigest(compiled),
        @"restoreMs" : @(restoreMs),
        @"compileMs" : @(compileMs),
        @"supplementBytes" : @(restored.supplementBytes),
        @"restoredBytes" : @(restored.restoredBytes)
    };
    NSError* error = nil;
    NSData* data = [NSJSONSerialization dataWithJSONObject:done options:NSJSONWritingSortedKeys error:&error];
    require([data writeToFile:receipt options:NSDataWritingAtomic error:&error], "cannot record the model cache");
    report[@"preparation"] = @{@"cached" : @NO, @"original" : done};
    return compiled;
}

- (NSDictionary*)measure:(LabRoute)route onlyTryOut:(BOOL)tryOut progress:(void (^)(NSString*, double))progress {
    @autoreleasepool {
        NSMutableDictionary* report = [@{
            @"schema" : @1,
            @"backend" : kBackend,
            @"route" : route == LabRouteANE ? @"ane" : @"native",
            @"mode" : tryOut ? @"try-out" : @"full",
            @"valid" : @NO,
            @"cancelled" : @NO,
            @"startedAt" : [[NSISO8601DateFormatter new] stringFromDate:NSDate.date],
            @"system" : NSProcessInfo.processInfo.operatingSystemVersionString,
            @"hardware" : hardware(),
            @"audioSHA256" : _audioSHA256,
            @"supplementSHA256" : _supplementSHA256,
            @"environmentAtStart" : environment()
        } mutableCopy];
        Stage stage;
        const Step step = reporter(_cancelled, stage, progress);
        try {
            step("check", 0);
            auto pcm = readPCM([self inputFile:@"input.pcm"].fileSystemRepresentation);
            Digest digest;
            digest.add(pcm.data(), pcm.size() * sizeof(pcm[0]));
            require([digest.hex() isEqual:_audioSHA256], "input.pcm does not have the expected SHA-256");
            // For both routes and before the model cache is used, so that a report
            // never names a supplement that is not there. The cache stays. The
            // engine checks the eight data files when it opens them.
            verifySupplement([self inputFile:@"encoder.supplement"].fileSystemRepresentation, _supplementSHA256.UTF8String);
            if (tryOut) pcm.resize(std::min(pcm.size(), kTryOutSamples));

            BenchmarkOptions options;
            options.data = _input.fileSystemRepresentation;
            options.route = route == LabRouteANE ? "ane" : "native";
            if (route == LabRouteANE) options.compiled = [self prepare:report step:step].fileSystemRepresentation;
            options.step = step;
#ifdef ASR_STATE_EXPERIMENT
            StateEngine state;
            if (route == LabRouteANE) {
                state = candidate(options.compiled);
                options.custom = state.engine;
            }
            NSDictionary* benchmark = runBenchmark(options, pcm);
            if (state.info) report[@"state"] = describe(*state.info);
#else
            NSDictionary* benchmark = runBenchmark(options, pcm);
#endif
            report[@"benchmark"] = benchmark;
            if (![benchmark[@"complete"] boolValue]) {
                // The next start prepares the models again if they do not load.
                if (route == LabRouteANE && !_cancelled && [benchmark[@"failedPhase"] isEqual:@"load"])
                    [NSFileManager.defaultManager removeItemAtPath:@(options.compiled.c_str()) error:nil];
                throw std::runtime_error([benchmark[@"error"] UTF8String] ?: "the run failed");
            }
            NSDictionary* pass = [benchmark[@"passes"] firstObject];
            require([pass[@"samples"] unsignedLongLongValue] == pcm.size(), "the audio was not fully used");
            NSUInteger characters = 0;
            for (NSDictionary* final in pass[@"finals"]) characters += [final[@"text"] length];
            require(characters > 0, "there is no text");
            if (route == LabRouteANE) require([pass[@"coreML"][@"predictions"] unsignedLongLongValue] > 0, "Core ML was not used");
            require([NSJSONSerialization isValidJSONObject:report], "the report has an invalid number");
            if (_cancelled) throw Cancelled();
            report[@"valid"] = @YES;
        } catch (const std::exception& error) {
            report[@"valid"] = @NO;
            report[@"cancelled"] = @(bool(_cancelled));
            report[@"error"] = @(error.what()) ?: @"unknown error";
            report[@"failedPhase"] = @(stage.phase.c_str());
        }
        report[@"environmentAtEnd"] = environment();
        return report;
    }
}

- (NSDictionary*)prepareModels:(void (^)(NSString*, double))progress {
    @autoreleasepool {
        Stage stage;
        const Step step = reporter(_cancelled, stage, progress);
        NSString* compiled = nil;
        try {
            step("check", 0);
            verifySupplement([self inputFile:@"encoder.supplement"].fileSystemRepresentation, _supplementSHA256.UTF8String);
            compiled = [self prepare:[NSMutableDictionary new] step:step];
            step("open", 0);
            const auto model = openModel(_input.fileSystemRepresentation);
            step("load", 0);
            loadModels(compiled.fileSystemRepresentation, model.get(), step);
            if (_cancelled) throw Cancelled();
            return @{@"completed" : @YES, @"cancelled" : @NO};
        } catch (const std::exception& error) {
            // As in measure: the next start prepares the models again if they do not load.
            if (compiled && !_cancelled && stage.phase == "load") [NSFileManager.defaultManager removeItemAtPath:compiled error:nil];
            return @{
                @"completed" : @NO,
                @"cancelled" : @(bool(_cancelled)),
                @"error" : @(error.what()) ?: @"unknown error",
                @"failedPhase" : @(stage.phase.c_str())
            };
        }
    }
}

@end
