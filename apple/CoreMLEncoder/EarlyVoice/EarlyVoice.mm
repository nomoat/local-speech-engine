#include "LocalSpeechEarly.h"

#include "Benchmark.h"
#include "CacheFolder.h"
#include "CoreMLState.h"
#include "Handoff.h"
#include "PackageRestore.h"
#include "SegmentRecognizer.h"
#include "StateEngine.h"
#import "LabRun.h"
#ifdef EARLY_VOICE_TEST
#include "LocalSpeechEarlyTest.h"
#include <atomic>
#include <limits>
#include <thread>
#endif

#include <cstring>

// The lab app's cache code, used as it is: it checks, restores and compiles, and
// writes its receipt last. Declared here so that the lab does not change.
@interface LabRun (Preparation)
- (NSString*)inputFile:(NSString*)name;
- (NSString*)prepare:(NSMutableDictionary*)report step:(const Step&)step;
@end

@interface EarlyPreparation : LabRun
@property(nonatomic, copy) NSString* supplement;
@end
@implementation EarlyPreparation
// The app keeps the supplement outside the folder of the eight data files.
- (NSString*)inputFile:(NSString*)name {
    return [name isEqual:@"encoder.supplement"] ? self.supplement : [super inputFile:name];
}
@end

namespace {

constexpr int kBlocks = 24;
constexpr int kHistoryRows = 800; // 32 s, for utterances of at most 30 s.
constexpr auto kPredictionLimit = std::chrono::milliseconds(1000);

// Core ML can also raise. That must not end the process if it can be caught.
template <typename Body> void guarded(Body body) {
    std::string reason;
    @try {
        body();
        return;
    } @catch (NSException* exception) {
        reason = exception.reason.UTF8String ?: "exception";
    }
    throw std::runtime_error(reason);
}

#ifdef EARLY_VOICE_TEST
std::atomic<int> fault{LSTX_FAULT_NONE};
void injectFault(asr::Matrix& x) {
    switch (fault.exchange(LSTX_FAULT_NONE)) {
    case LSTX_FAULT_THROW:
        std::fill(x.data.begin(), x.data.end(), std::numeric_limits<float>::quiet_NaN());
        throw std::runtime_error("injected failure");
    case LSTX_FAULT_STALL: std::this_thread::sleep_for(std::chrono::seconds(3)); break;
    default: break;
    }
}
#endif

struct CoreMLAccelerator final : early::Accelerator {
    const std::shared_ptr<LSTModel> model; // The state refers to its tables.
    std::unique_ptr<CoreMLState> state;

    CoreMLAccelerator(std::shared_ptr<LSTModel> m, const std::string& compiled, const Step& step) : model(std::move(m)) {
        state = std::make_unique<CoreMLState>(compiled, Units::cpuAndNeuralEngine, dataSources(), segmentModel(model.get()),
                                              CoreMLState::Reset::masked, step);
        requireUnits(*state, "ane");
        if (state->blocks() != kBlocks || state->rows() != kHistoryRows) throw std::runtime_error("the model does not have 24 blocks and 800 rows");
    }
    ~CoreMLAccelerator() override {
        @autoreleasepool {
            state.reset();
        }
    }
    int rows() const override { return state->rows(); }
    void run(asr::Matrix& x, int previous) override {
        guarded([&] { state->run(x, previous); });
        state->takeStats(); // It keeps one number for each group otherwise.
#ifdef EARLY_VOICE_TEST
        injectFault(x);
#endif
    }
    // The first predictions can be slow. The next utterance hides these rows.
    void warmUp(const Step& step) {
        for (int previous = 0; previous < 8; previous += 4) {
            step("warm-up", 0); // Throws after a stop, also one during the load.
            asr::Matrix x(4, asr::kAcoustic);
            // Any finite input without a constant row, which could divide by zero.
            for (size_t i = 0; i < x.data.size(); ++i) x.data[i] = float(int(i * 7 % 11) - 5) * .1f;
            guarded([&] { state->run(x, previous); });
        }
        state->takeStats();
    }
};

NSString* text(const std::string& value) {
    NSString* result = @(value.c_str());
    if (!result) throw std::runtime_error("a path is not valid UTF-8");
    return result;
}

struct Request {
    std::shared_ptr<LSTModel> model;
    std::string data, supplement, digest, cache;
};

std::unique_ptr<early::Accelerator> prepareEncoder(const Request& request, const Step& step) {
    @autoreleasepool {
        std::unique_ptr<CoreMLAccelerator> result;
        guarded([&] {
            step("check", 0);
            // LabRun deletes everything stale in the folder it gets.
            const auto cache = early::cacheFolder(request.cache, request.data, request.supplement);
            verifySupplement(request.supplement, request.digest);
            EarlyPreparation* preparation = [[EarlyPreparation alloc] initWithInput:text(request.data)
                                                                              cache:text(cache)
                                                                        audioSHA256:@""
                                                                   supplementSHA256:text(request.digest)];
            preparation.supplement = text(request.supplement);
            NSString* compiled = [preparation prepare:[NSMutableDictionary new] step:step];
            step("load", 0);
            try {
                result = std::make_unique<CoreMLAccelerator>(request.model, compiled.fileSystemRepresentation, step);
            } catch (const early::Stopped&) {
                throw;
            } catch (const std::exception&) {
                // As in the lab: the next preparation compiles again.
                [NSFileManager.defaultManager removeItemAtPath:compiled error:nil];
                throw;
            }
            result->warmUp(step);
        });
        return result;
    }
}

NSDictionary* describe(const early::Segment& s) {
    return @{
        @"id" : @(s.id),
        @"acceleratedGroups" : @(s.acceleratedGroups),
        @"nativeGroups" : @(s.nativeGroups),
        @"replayedGroups" : @(s.replayedGroups),
        @"replayMs" : @(s.replayMs),
        @"nativeCause" : @(early::name(s.cause)),
        @"nativeFailed" : @(s.nativeFailed)
    };
}

} // namespace

struct LSTXSession {
    std::shared_ptr<LSTModel> model;
    std::string directory;
    std::shared_ptr<early::Handoff> handoff;
};

LSTXSession* lstx_open(const char* directory, LSTStatus* status, int* file) {
    LSTModel* model = lst_model_open(directory, status, file);
    if (!model) return nullptr;
    try {
        std::shared_ptr<LSTModel> owner(model, lst_model_close); // Closes it also if this throws.
        return new LSTXSession{std::move(owner), directory, early::Handoff::make(kPredictionLimit)};
    } catch (...) {
        if (status) *status = LST_NO_MEMORY;
        return nullptr;
    }
}

void lstx_close(LSTXSession* session) {
    if (!session) return;
    session->handoff->allow(false);
    session->handoff->unload();
    delete session;
}

const LSTModel* lstx_model(const LSTXSession* session) { return session ? session->model.get() : nullptr; }

LSTRecognizer* lstx_recognizer_open(LSTXSession* session) {
    if (!session) return nullptr;
    try {
        auto group = session->handoff->open([model = session->model] { return asr::nativeBlocks(segmentModel(model.get()), 0, kBlocks); });
        return group ? openGroupRecognizer(session->model.get(), std::move(group)) : nullptr;
    } catch (...) {
        return nullptr;
    }
}

void lstx_allow(LSTXSession* session, bool allowed) {
    if (session) session->handoff->allow(allowed);
}

LSTXStart lstx_prepare(LSTXSession* session, const char* supplement, const char* digest, const char* cache) {
    if (!session || !supplement || !digest || !cache) return LSTX_INVALID;
    try {
        const std::string expected = digest;
        if (expected.size() != 64 || expected.find_first_not_of("0123456789abcdef") != std::string::npos) return LSTX_INVALID;
        const Request request{session->model, session->directory, supplement, expected, cache};
        switch (session->handoff->prepare([request](const Step& step) { return prepareEncoder(request, step); })) {
        case early::Handoff::Start::started: return LSTX_STARTED;
        case early::Handoff::Start::alreadyReady: return LSTX_READY;
        case early::Handoff::Start::notAllowed: return LSTX_NOT_ALLOWED;
        case early::Handoff::Start::busy: return LSTX_BUSY;
        }
    } catch (...) {
    }
    return LSTX_FAILED;
}

void lstx_unload(LSTXSession* session) {
    if (session) session->handoff->unload();
}

char* lstx_copy_status(const LSTXSession* session) {
    if (!session) return nullptr;
    @autoreleasepool {
        try {
            const auto s = session->handoff->snapshot();
            NSMutableArray *stages = [NSMutableArray new], *recent = [NSMutableArray new];
            for (const auto& stage : s.stages) [stages addObject:@{@"name" : @(stage.name.c_str()) ?: @"", @"ms" : @(stage.ms)}];
            for (const auto& segment : s.recent) [recent addObject:describe(segment)];
            NSDictionary* status = @{
                @"schema" : @"early-voice-1",
                @"allowed" : @(s.allowed),
                @"state" : @(s.state.c_str()),
                @"threadAlive" : @(s.threadAlive),
                @"stages" : stages,
                @"error" : @(s.error.c_str()) ?: @"unreadable error", // A cut can split a character.
                @"predictions" : @(s.predictions),
                @"predictMs" : @(s.predictMs),
                @"longestPredictMs" : @(s.longestPredictMs),
                @"finishedSegments" : @(s.segments),
                @"recentSegments" : recent
            };
            NSData* data = [NSJSONSerialization dataWithJSONObject:status options:NSJSONWritingSortedKeys error:nil];
            return data ? strndup(static_cast<const char*>(data.bytes), data.length) : nullptr;
        } catch (...) {
            return nullptr;
        }
    }
}

#ifdef EARLY_VOICE_TEST
void lstx_test_fault(LSTXFault value) { fault = value; }
#endif
