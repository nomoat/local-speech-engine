#include "Benchmark.h"
#include "SegmentRecognizer.h"

#include <mach/mach.h>
#include <sys/resource.h>
#include <time.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <deque>
#include <fstream>
#include <functional>
#include <iterator>
#include <stdexcept>
#include <thread>

namespace {

using Clock = std::chrono::steady_clock;
using DetectorHandle = std::unique_ptr<LSTDetector, decltype(&lst_detector_close)>;

double ms(Clock::duration d) { return std::chrono::duration<double, std::milli>(d).count(); }
void require(bool ok, const std::string& reason) {
    if (!ok) throw std::runtime_error(reason);
}
NSString* string(const std::string& s) { return [[NSString alloc] initWithBytes:s.data() length:s.size() encoding:NSUTF8StringEncoding] ?: @""; }

double threadCPU() { return double(clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID)) / 1e6; }

double percentile(std::vector<float> values, double p) {
    if (values.empty()) return 0;
    std::sort(values.begin(), values.end());
    return values[size_t(std::lround(p * double(values.size() - 1)))];
}
NSArray* numbers(const std::vector<double>& values) {
    NSMutableArray* result = [NSMutableArray new];
    for (double v : values) [result addObject:@(v)];
    return result;
}

} // namespace

NSDictionary* summary(const std::vector<float>& values) {
    return @{@"count" : @(values.size()), @"p50" : @(percentile(values, .5)), @"p95" : @(percentile(values, .95)),
             @"max" : @(percentile(values, 1))};
}

double processCPUMs() {
    rusage usage{};
    getrusage(RUSAGE_SELF, &usage);
    const auto ms = [](timeval t) { return double(t.tv_sec) * 1e3 + double(t.tv_usec) / 1e3; };
    return ms(usage.ru_utime) + ms(usage.ru_stime);
}

NSDictionary* processMemory() {
    task_vm_info_data_t info{};
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, reinterpret_cast<task_info_t>(&info), &count) != KERN_SUCCESS) return @{};
    const auto mib = [](double bytes) { return @(bytes / (1 << 20)); };
    // Neural memory can be charged outside the footprint, so report both.
    return @{
        @"footprintMiB" : mib(double(info.phys_footprint)),
        @"footprintPeakMiB" : mib(double(info.ledger_phys_footprint_peak)),
        @"neuralFootprintMiB" : mib(double(info.ledger_tag_neural_footprint)),
        @"neuralOutsideFootprintMiB" : mib(double(info.ledger_tag_neural_nofootprint_total)),
        @"residentMiB" : mib(double(info.resident_size))
    };
}

Samples readPCM(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    require(bool(file), "cannot open the PCM file");
    const std::string bytes{std::istreambuf_iterator<char>(file), {}};
    require(!bytes.empty() && bytes.size() % 2 == 0 && bytes.compare(0, 4, "RIFF") != 0, "expected headerless 16 kHz mono PCM16");
    Samples result(bytes.size() / 2);
    std::memcpy(result.data(), bytes.data(), bytes.size());
    return result;
}

double parseSeconds(const std::string& text) {
    size_t used = 0;
    double value = 0;
    try {
        value = std::stod(text, &used);
    } catch (const std::exception&) {
        used = 0;
    }
    require(used && used == text.size() && std::isfinite(value), "the seconds must be a finite number");
    return value;
}

Units parseUnits(const std::string& name) {
    if (name == "cpu") return Units::cpuOnly;
    if (name == "ane") return Units::cpuAndNeuralEngine;
    if (name == "all") return Units::all;
    if (name == "gpu") return Units::cpuAndGPU;
    throw std::runtime_error("unknown compute units: " + name);
}

std::vector<std::string> dataSources() {
    std::vector<std::string> result;
    for (int i = 0; i < lst_file_count(); ++i) result.push_back(std::string(lst_file(i)->name) + ":" + lst_file(i)->sha256);
    return result;
}

ModelHandle openModel(const std::string& folder) {
    LSTStatus status;
    int file;
    ModelHandle model(lst_model_open(folder.c_str(), &status, &file), lst_model_close);
    require(bool(model), "cannot open the model data, status " + std::to_string(status) + ", file " + std::to_string(file));
    return model;
}

namespace {

// The segmentation of the Impo trial (LocalSpeechSegmenter): the VAD v4 main
// window, one second of pre-roll, a soft limit of 20 s and a hard limit of 30 s.
class Segmenter {
public:
    std::function<void(int64_t)> onBegin;
    std::function<void(const Samples&)> onAudio;
    std::function<void(int64_t, const char*)> onEnd;

    void consume(const int16_t* hop, const float* probability) {
        position += kHop;
        if (active) {
            audio.insert(audio.end(), hop, hop + kHop);
        } else {
            recent.insert(recent.end(), hop, hop + kHop);
            if (recent.size() > kPreRoll) recent.erase(recent.begin(), recent.end() - kPreRoll);
        }
        if (!probability) return;
        quiet = *probability < .5f ? quiet + 1 : 0;
        const size_t length = active ? 208 : 48;
        const int needed = active ? 193 : 24;
        const bool match = (*probability >= .5f) != active;
        flags.push_back(match);
        matches += match;
        if (flags.size() > length) {
            matches -= flags.front();
            flags.pop_front();
        }
        if (flags.size() == length && matches >= needed) {
            flags.clear();
            matches = 0;
            if (active) end("pause");
            else begin();
        } else if (active) {
            const auto spoken = position - start;
            if (spoken >= 320000 && quiet >= 20) cut("long");
            else if (spoken >= 480000) cut("limit");
        }
    }

    // Delivers the audio of one input block in a single push, like the app.
    void flush() {
        if (!audio.empty()) onAudio(audio);
        audio.clear();
    }

    void finish(const int16_t* tail, size_t count) {
        position += int64_t(count);
        if (!active) {
            recent.insert(recent.end(), tail, tail + count);
            if (matches < 10) return;
            begin();
        } else {
            audio.insert(audio.end(), tail, tail + count);
        }
        end("stop");
    }

private:
    static constexpr int kHop = 160;
    static constexpr size_t kPreRoll = 16000;
    int64_t position = 0, start = 0;
    bool active = false;
    int matches = 0, quiet = 0;
    std::deque<bool> flags;
    Samples recent, audio;

    void begin() {
        flush();
        active = true;
        start = position - int64_t(recent.size());
        onBegin(start);
        audio = std::move(recent);
        recent.clear();
    }
    void end(const char* reason) {
        flush();
        active = false;
        onEnd(position, reason);
    }
    void cut(const char* reason) {
        flush();
        onEnd(position, reason);
        start = position;
        onBegin(start);
    }
};

// Highest values seen inside one pass, unlike the peak of the whole process.
struct MemorySamples {
    double footprint = 0, neural = 0;
    int count = 0;
    void add() {
        @autoreleasepool {
            NSDictionary* now = processMemory();
            footprint = std::max(footprint, [now[@"footprintMiB"] doubleValue]);
            neural = std::max(neural, [now[@"neuralOutsideFootprintMiB"] doubleValue]);
            ++count;
        }
    }
    NSDictionary* json() const {
        return @{@"footprintMaxMiB" : @(footprint), @"neuralOutsideFootprintMaxMiB" : @(neural), @"count" : @(count)};
    }
};

struct Run {
    LSTRecognizer* recognizer;
    CoreMLEngine* coreML; // Null for the CPU engine.
    const LSTModel* model;
    const Step& step;

    [[noreturn]] void fail(const char* stage) const {
        const std::string reason = coreML ? coreML->lastError() : "";
        throw std::runtime_error(std::string(stage) + " failed" + (reason.empty() ? "" : ": " + reason));
    }

    NSDictionary* pass(const Samples& pcm, bool realtime) {
        DetectorHandle detector(lst_detector_open(model), lst_detector_close);
        require(bool(detector), "cannot open the detector");
        if (coreML) coreML->takeStats();
        NSMutableArray *updates = [NSMutableArray new], *finals = [NSMutableArray new];
        std::string current;
        std::vector<float> flushes, pushes;
        double asrWall = 0, asrCPU = 0, worstLag = 0, firstText = -1;
        MemorySamples sampled;
        const double cpu = processCPUMs();
        const auto start = Clock::now();
        size_t heard = 0;
        int64_t began = 0;

        const auto timed = [&](auto call, std::vector<float>& durations, const char* stage) {
            const double before = threadCPU();
            const auto from = Clock::now();
            const char* delta = call();
            const double wall = ms(Clock::now() - from);
            asrCPU += threadCPU() - before;
            asrWall += wall;
            durations.push_back(float(wall));
            if (!delta) fail(stage);
            if (!*delta) return;
            if (firstText < 0) firstText = ms(Clock::now() - start);
            current += delta;
            [updates addObject:@[ @(heard), string(delta) ]];
        };

        Segmenter segmenter;
        segmenter.onBegin = [&](int64_t sample) { began = sample; };
        segmenter.onAudio = [&](const Samples& audio) {
            if (lst_recognizer_needs_boundary(recognizer))
                timed([&] { return lst_recognizer_finish(recognizer); }, flushes, "finish");
            timed([&] { return lst_recognizer_push(recognizer, audio.data(), audio.size()); }, pushes, "push");
        };
        segmenter.onEnd = [&](int64_t sample, const char* reason) {
            timed([&] { return lst_recognizer_finish(recognizer); }, flushes, "finish");
            [finals addObject:@{@"begin" : @(began), @"end" : @(sample), @"reason" : @(reason), @"text" : string(current)}];
            current.clear();
        };

        constexpr size_t kBlock = 512; // 32 ms
        size_t done = 0;
        while (heard < pcm.size()) {
            heard = std::min(pcm.size(), heard + kBlock);
            const auto due = start + std::chrono::microseconds(int64_t(heard) * 1000000 / 16000);
            if (realtime) std::this_thread::sleep_until(due);
            if (step) step("measure", double(heard) / double(pcm.size()));
            if (heard % (16 * kBlock) == 0) sampled.add(); // About twice a second.
            @autoreleasepool {
                for (; heard - done >= 160; done += 160) {
                    float scores[4];
                    const int n = lst_detector_push(detector.get(), pcm.data() + done, 160, scores, 4);
                    require(n >= 0, "the detector failed");
                    segmenter.consume(pcm.data() + done, n ? &scores[n - 1] : nullptr);
                }
                segmenter.flush();
            }
            if (realtime) worstLag = std::max(worstLag, ms(Clock::now() - due));
        }
        const double replayed = ms(Clock::now() - start);
        segmenter.finish(pcm.data() + done, pcm.size() - done);
        const double wall = ms(Clock::now() - start), used = processCPUMs() - cpu;
        sampled.add();
        const double seconds = double(pcm.size()) / 16000;
        NSMutableDictionary* result = [@{
            @"audioSeconds" : @(seconds),
            @"samples" : @(heard),
            @"wallMs" : @(wall),
            @"finishMs" : @(wall - replayed),
            // This process only. Work in system services is not included.
            @"processCPUMs" : @(used),
            @"processCPUPercentOfAudio" : @(used / seconds / 10),
            @"recognizerCallerCPUMs" : @(asrCPU),
            @"recognizerWallMs" : @(asrWall),
            @"firstTextMs" : @(firstText),
            @"pushMs" : summary(pushes),
            @"finishCallMs" : summary(flushes),
            @"memory" : processMemory(),
            @"sampledMemory" : sampled.json(),
            @"updates" : updates,
            @"finals" : finals
        } mutableCopy];
        if (realtime) result[@"worstLagMs"] = @(worstLag);
        if (coreML) {
            const auto stats = coreML->takeStats();
            if (stats.states) result[@"coreMLStates"] = @{@"created" : @(stats.states), @"wallMs" : @(stats.stateMs)};
            NSMutableDictionary* core = [@{
                @"groups" : @(stats.groups),
                @"predictions" : @(stats.predictions),
                @"predictWallMs" : @(stats.predictMs),
                @"convertWallMs" : @(stats.convertMs),
                @"groupPredictMs" : summary(stats.groupMs),
                @"missedOutputBackings" : @(stats.missedBackings)
            } mutableCopy];
            // Only encoders that measure these report them.
            if (!stats.runMs.empty()) {
                core[@"groupRunMs"] = summary(stats.runMs);
                core[@"predictCallerCPUMs"] = @(stats.predictCallerCPUMs);
                core[@"convertCallerCPUMs"] = @(stats.convertCallerCPUMs);
            }
            if (stats.appendMs > 0 || stats.clears)
                core[@"history"] = @{@"appendWallMs" : @(stats.appendMs), @"appendCallerCPUMs" : @(stats.appendCallerCPUMs),
                                     @"clears" : @(stats.clears), @"clearWallMs" : @(stats.clearMs)};
            result[@"coreML"] = core;
        }
        return result;
    }
};

} // namespace

NSDictionary* runBenchmark(const BenchmarkOptions& options, const Samples& pcm) {
    const auto& route = options.route;
    const bool realtime = options.realtime;
    std::string phase;
    const auto enter = [&](const char* name) {
        phase = name;
        if (options.step) options.step(name, 0);
    };
    NSMutableDictionary* report = [@{@"kind" : @"run", @"route" : string(route), @"pace" : realtime ? @"realtime" : @"fast",
                                     @"engine" : @(lst_version()), @"complete" : @NO, @"system" : NSProcessInfo.processInfo.operatingSystemVersionString} mutableCopy];
    NSMutableArray* results = [NSMutableArray new];
    report[@"passes"] = results;
    try {
        report[@"memoryAtStart"] = processMemory();
        enter("open");
        const auto opening = Clock::now();
        auto model = openModel(options.data);
        report[@"openMs"] = @(ms(Clock::now() - opening));
        std::shared_ptr<CoreMLEngine> coreML;
        RecognizerHandle recognizer(nullptr, lst_recognizer_close);
        if (!options.custom.load && route == "native") {
            recognizer.reset(lst_recognizer_open(model.get()));
        } else if (!options.custom.load && route == "segments") {
            recognizer.reset(openSegmentRecognizer(model.get(), asr::nativeSegments(segmentModel(model.get()))));
        } else {
            enter("load");
            const double cpu = processCPUMs();
            const auto start = Clock::now();
            const Step loading = [&](const char*, double fraction) {
                if (options.step) options.step("load", fraction);
            };
            std::shared_ptr<CoreMLSegments> segments;
            if (options.custom.load) coreML = options.custom.load(model.get(), loading);
            else coreML = segments = std::make_shared<CoreMLSegments>(options.compiled, parseUnits(route), dataSources(), loading);
            report[@"load"] = @{@"wallMs" : @(ms(Clock::now() - start)), @"processCPUMs" : @(processCPUMs() - cpu), @"eachMs" : numbers(coreML->loadMs())};
            report[@"settings"] = string(coreML->settings());
            recognizer.reset(segments ? openSegmentRecognizer(model.get(), segments) : options.custom.open(model.get()));
        }
        require(bool(recognizer), "cannot open the recognizer");
        report[@"memoryAfterLoad"] = processMemory();

        // Two seconds of silence, then finish. Its output is discarded, and the
        // first Core ML group stays out of the steady numbers.
        enter("warm-up");
        Run context{recognizer.get(), coreML.get(), model.get(), options.step};
        const Samples silence(32000);
        const double cpu = processCPUMs();
        const auto start = Clock::now();
        if (!lst_recognizer_push(recognizer.get(), silence.data(), silence.size())) context.fail("warm-up push");
        if (!lst_recognizer_finish(recognizer.get())) context.fail("warm-up finish");
        NSMutableDictionary* warm = [@{@"wallMs" : @(ms(Clock::now() - start)), @"processCPUMs" : @(processCPUMs() - cpu)} mutableCopy];
        if (coreML) {
            const auto stats = coreML->takeStats();
            require(stats.groups > 0 && stats.predictions == stats.groups * coreML->predictionsPerGroup(), "Core ML was not used");
            warm[@"firstGroupPredictMs"] = @(stats.groupMs.front());
            warm[@"groupPredictMs"] = summary(stats.groupMs);
        }
        report[@"warmUp"] = warm;

        enter("measure");
        for (int i = 0; i < options.passes; ++i) {
            NSDictionary* result = context.pass(pcm, realtime);
            if (coreML) {
                const auto groups = [result[@"coreML"][@"groups"] unsignedLongLongValue];
                require([result[@"finals"] count] == 0 || groups > 0, "Core ML was not used");
                require([result[@"coreML"][@"predictions"] unsignedLongLongValue] == groups * coreML->predictionsPerGroup(), "missing predictions");
            }
            [results addObject:result];
        }
        // The last chance to stop a run that must not count.
        if (options.step) options.step("measure", 1);
        BOOL equal = YES;
        for (NSDictionary* result in results) equal &= [result[@"updates"] isEqual:results.firstObject[@"updates"]];
        report[@"passesHaveEqualUpdates"] = @(equal);
        report[@"complete"] = @YES;
    } catch (const std::exception& error) {
        // Keep earlier passes for diagnosis, but never as a finished result.
        report[@"error"] = string(error.what());
        report[@"failedPhase"] = string(phase);
    }
    return report;
}
