// Command line experiment. Runs the whole recognizer over PCM and prints JSON.
//
//   coreml-asr restore <data> <supplement> <expected SHA-256> <new packages folder>
//   coreml-asr compile <packages> <new compiled folder>
//   coreml-asr plan <compiled> <cpu|ane|all|gpu>
//   coreml-asr compare <data> <compiled> <cpu|ane|all|gpu> <pcm> [seconds]
//   coreml-asr run <data> <native|segments|cpu|ane|all|gpu> <compiled or -> <pcm> <realtime|fast> [passes]
//
// "native" is the product engine. "segments" is the same engine called through
// the segment interface. The other routes name the Core ML compute units that
// were allowed, which does not prove where the work ran.
#include "CoreMLSegments.h"
#include "PackageRestore.h"
#include "SegmentRecognizer.h"

#import <Foundation/Foundation.h>
#include <mach/mach.h>
#include <sys/resource.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <deque>
#include <fstream>
#include <functional>
#include <iostream>
#include <iterator>
#include <thread>

namespace {

using Clock = std::chrono::steady_clock;
using Samples = std::vector<int16_t>;

double ms(Clock::duration d) { return std::chrono::duration<double, std::milli>(d).count(); }
void require(bool ok, const std::string& reason) {
    if (!ok) throw std::runtime_error(reason);
}
NSString* string(const std::string& s) { return [[NSString alloc] initWithBytes:s.data() length:s.size() encoding:NSUTF8StringEncoding] ?: @""; }

void print(NSDictionary* value) {
    NSError* error = nil;
    NSData* data = [NSJSONSerialization dataWithJSONObject:value options:NSJSONWritingPrettyPrinted | NSJSONWritingSortedKeys error:&error];
    require(data != nil, "cannot write JSON");
    std::cout.write(static_cast<const char*>(data.bytes), std::streamsize(data.length)) << std::endl;
}

double processCPU() {
    rusage usage{};
    getrusage(RUSAGE_SELF, &usage);
    const auto ms = [](timeval t) { return double(t.tv_sec) * 1e3 + double(t.tv_usec) / 1e3; };
    return ms(usage.ru_utime) + ms(usage.ru_stime);
}
double threadCPU() { return double(clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID)) / 1e6; }

NSDictionary* memory() {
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

double percentile(std::vector<float> values, double p) {
    if (values.empty()) return 0;
    std::sort(values.begin(), values.end());
    return values[size_t(std::lround(p * double(values.size() - 1)))];
}
NSDictionary* summary(const std::vector<float>& values) {
    return @{@"count" : @(values.size()), @"p50" : @(percentile(values, .5)), @"p95" : @(percentile(values, .95)),
             @"max" : @(percentile(values, 1))};
}
int64_t folderBytes(const std::string& path) {
    int64_t total = 0;
    for (NSURL* url in [NSFileManager.defaultManager enumeratorAtURL:[NSURL fileURLWithPath:@(path.c_str())]
                                          includingPropertiesForKeys:@[ NSURLFileSizeKey ] options:0 errorHandler:nil]) {
        NSNumber* size = nil;
        if ([url getResourceValue:&size forKey:NSURLFileSizeKey error:nil]) total += size.longLongValue;
    }
    return total;
}
NSArray* numbers(const std::vector<double>& values) {
    NSMutableArray* result = [NSMutableArray new];
    for (double v : values) [result addObject:@(v)];
    return result;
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

Units parseUnits(const std::string& name) {
    if (name == "cpu") return Units::cpuOnly;
    if (name == "ane") return Units::cpuAndNeuralEngine;
    if (name == "all") return Units::all;
    if (name == "gpu") return Units::cpuAndGPU;
    throw std::runtime_error("unknown compute units: " + name);
}

std::vector<std::string> sources() {
    std::vector<std::string> result;
    for (int i = 0; i < lst_file_count(); ++i) result.push_back(std::string(lst_file(i)->name) + ":" + lst_file(i)->sha256);
    return result;
}

using ModelHandle = std::unique_ptr<LSTModel, decltype(&lst_model_close)>;
using RecognizerHandle = std::unique_ptr<LSTRecognizer, decltype(&lst_recognizer_close)>;
using DetectorHandle = std::unique_ptr<LSTDetector, decltype(&lst_detector_close)>;

ModelHandle openModel(const std::string& folder) {
    LSTStatus status;
    int file;
    ModelHandle model(lst_model_open(folder.c_str(), &status, &file), lst_model_close);
    require(bool(model), "cannot open the model data, status " + std::to_string(status) + ", file " + std::to_string(file));
    return model;
}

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

struct Run {
    LSTRecognizer* recognizer;
    CoreMLSegments* coreML; // Null for the CPU engine.
    const LSTModel* model;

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
        const double cpu = processCPU();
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
        const double wall = ms(Clock::now() - start), used = processCPU() - cpu;
        const double seconds = double(pcm.size()) / 16000;
        NSMutableDictionary* result = [@{
            @"audioSeconds" : @(seconds),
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
            @"memory" : memory(),
            @"updates" : updates,
            @"finals" : finals
        } mutableCopy];
        if (realtime) result[@"worstLagMs"] = @(worstLag);
        if (coreML) {
            const auto stats = coreML->takeStats();
            result[@"coreML"] = @{
                @"groups" : @(stats.groups),
                @"predictions" : @(stats.predictions),
                @"predictWallMs" : @(stats.predictMs),
                @"convertWallMs" : @(stats.convertMs),
                @"groupPredictMs" : summary(stats.groupMs),
                @"missedOutputBackings" : @(stats.missedBackings)
            };
        }
        return result;
    }
};

int run(const std::string& data, const std::string& route, const std::string& compiled, const Samples& pcm, bool realtime, int passes) {
    NSMutableDictionary* report = [@{@"kind" : @"run", @"route" : string(route), @"pace" : realtime ? @"realtime" : @"fast",
                                     @"engine" : @(lst_version()), @"complete" : @NO, @"system" : NSProcessInfo.processInfo.operatingSystemVersionString} mutableCopy];
    NSMutableArray* results = [NSMutableArray new];
    report[@"passes"] = results;
    try {
        report[@"memoryAtStart"] = memory();
        auto model = openModel(data);
        std::shared_ptr<CoreMLSegments> coreML;
        RecognizerHandle recognizer(nullptr, lst_recognizer_close);
        if (route == "native") {
            recognizer.reset(lst_recognizer_open(model.get()));
        } else if (route == "segments") {
            recognizer.reset(openSegmentRecognizer(model.get(), asr::nativeSegments(segmentModel(model.get()))));
        } else {
            const double cpu = processCPU();
            const auto start = Clock::now();
            coreML = std::make_shared<CoreMLSegments>(compiled, parseUnits(route), sources());
            report[@"load"] = @{@"wallMs" : @(ms(Clock::now() - start)), @"processCPUMs" : @(processCPU() - cpu), @"eachMs" : numbers(coreML->loadMs())};
            report[@"settings"] = string(coreML->settings());
            recognizer.reset(openSegmentRecognizer(model.get(), coreML));
        }
        require(bool(recognizer), "cannot open the recognizer");
        report[@"memoryAfterLoad"] = memory();

        // Two seconds of silence, then finish. Its output is discarded, and the
        // first Core ML group stays out of the steady numbers.
        Run context{recognizer.get(), coreML.get(), model.get()};
        const Samples silence(32000);
        const double cpu = processCPU();
        const auto start = Clock::now();
        if (!lst_recognizer_push(recognizer.get(), silence.data(), silence.size())) context.fail("warm-up push");
        if (!lst_recognizer_finish(recognizer.get())) context.fail("warm-up finish");
        NSMutableDictionary* warm = [@{@"wallMs" : @(ms(Clock::now() - start)), @"processCPUMs" : @(processCPU() - cpu)} mutableCopy];
        if (coreML) {
            const auto stats = coreML->takeStats();
            require(stats.groups > 0 && stats.predictions == stats.groups * asr::EncoderSegments::kCount, "Core ML was not used");
            warm[@"firstGroupPredictMs"] = @(stats.groupMs.front());
            warm[@"groupPredictMs"] = summary(stats.groupMs);
        }
        report[@"warmUp"] = warm;

        for (int i = 0; i < passes; ++i) {
            NSDictionary* result = context.pass(pcm, realtime);
            if (coreML) {
                const auto groups = [result[@"coreML"][@"groups"] unsignedLongLongValue];
                require([result[@"finals"] count] == 0 || groups > 0, "Core ML was not used");
                require([result[@"coreML"][@"predictions"] unsignedLongLongValue] == groups * asr::EncoderSegments::kCount, "missing predictions");
            }
            [results addObject:result];
        }
        BOOL equal = YES;
        for (NSDictionary* result in results) equal &= [result[@"updates"] isEqual:results.firstObject[@"updates"]];
        report[@"passesHaveEqualUpdates"] = @(equal);
        report[@"complete"] = @YES;
        print(report);
        return 0;
    } catch (const std::exception& error) {
        // Keep earlier passes for diagnosis, but never as a finished result.
        report[@"error"] = string(error.what());
        print(report);
        std::cerr << "coreml-asr: " << error.what() << '\n';
        return 3;
    }
}

// Gives both implementations the same input for every segment, so that one
// segment's error does not hide in the next. The CPU result continues.
class Comparison final : public asr::EncoderSegments {
public:
    struct Error {
        double difference = 0, reference = 0, largest = 0, peak = 0;
        void add(const asr::Matrix& expected, const asr::Matrix& actual) {
            for (size_t i = 0; i < expected.data.size(); ++i) {
                const double e = expected.data[i], d = actual.data[i] - e;
                difference += d * d;
                reference += e * e;
                largest = std::max(largest, std::abs(d));
                peak = std::max(peak, std::abs(e));
            }
        }
        NSDictionary* json() const {
            return @{@"relativeRMS" : @(std::sqrt(difference / std::max(reference, 1e-30))), @"largestError" : @(largest), @"largestValue" : @(peak)};
        }
    };
    Error x[kCount], qkv[kCount];
    std::shared_ptr<CoreMLSegments> candidate;

    Comparison(std::unique_ptr<asr::EncoderSegments> native, std::shared_ptr<CoreMLSegments> other)
        : candidate(std::move(other)), reference(std::move(native)) {}

    void begin(const asr::Matrix& input) override {
        state = input;
        reference->begin(input);
    }
    void run(int segment, const asr::Matrix* attention, asr::Matrix* output) override {
        asr::Matrix actual(4, asr::kAcoustic), heads(4, 3 * asr::kHidden);
        candidate->begin(state);
        candidate->run(segment, attention, output ? &heads : nullptr);
        candidate->end(actual);
        reference->run(segment, attention, output);
        reference->end(state);
        x[segment].add(state, actual);
        if (output) qkv[segment].add(*output, heads);
    }
    void end(asr::Matrix& output) override { output = state; }

private:
    std::unique_ptr<asr::EncoderSegments> reference;
    asr::Matrix state{0, 0};
};

int compare(const std::string& data, const std::string& compiled, Units units, Samples pcm, double seconds) {
    auto model = openModel(data);
    auto coreML = std::make_shared<CoreMLSegments>(compiled, units, sources());
    auto comparison = std::make_shared<Comparison>(asr::nativeSegments(segmentModel(model.get())), coreML);
    RecognizerHandle recognizer(openSegmentRecognizer(model.get(), comparison), lst_recognizer_close);
    require(bool(recognizer), "cannot open the recognizer");
    pcm.resize(std::min(pcm.size(), size_t(std::clamp(seconds, 1., 40.) * 16000)));
    const bool ok = lst_recognizer_push(recognizer.get(), pcm.data(), pcm.size()) && lst_recognizer_finish(recognizer.get());
    require(ok, "comparison failed: " + coreML->lastError());
    NSMutableArray* segments = [NSMutableArray new];
    for (int i = 0; i < asr::EncoderSegments::kCount; ++i) {
        NSMutableDictionary* item = [@{@"segment" : @(i), @"x" : comparison->x[i].json()} mutableCopy];
        if (i + 1 < asr::EncoderSegments::kCount) item[@"qkv"] = comparison->qkv[i].json();
        [segments addObject:item];
    }
    const auto stats = coreML->takeStats();
    print(@{@"kind" : @"numerical comparison with CPU inputs, no transcript", @"settings" : string(coreML->settings()),
            @"audioSeconds" : @(double(pcm.size()) / 16000), @"predictions" : @(stats.predictions), @"segments" : segments});
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    @autoreleasepool {
        const std::vector<std::string> args(argv + 1, argv + argc);
        try {
            if (args.size() == 5 && args[0] == "restore") {
                NSDictionary* before = memory();
                const double cpu = processCPU();
                const auto start = Clock::now();
                const auto r = restorePackages(args[1], args[2], args[3], args[4]);
                print(@{@"kind" : @"restore", @"wallMs" : @(ms(Clock::now() - start)), @"processCPUMs" : @(processCPU() - cpu),
                        @"verifyMs" : @(r.verifyMs), @"assembleMs" : @(r.assembleMs), @"writeMs" : @(r.writeMs),
                        @"supplementBytes" : @(r.supplementBytes), @"restoredBytes" : @(r.restoredBytes), @"reusedBytes" : @(r.reusedBytes),
                        @"files" : @(r.files), @"matrices" : @(r.matrices), @"memoryAtStart" : before, @"memory" : memory()});
                return 0;
            }
            if (args.size() == 3 && args[0] == "compile") {
                NSDictionary* before = memory();
                const auto times = compileSegments(args[1], args[2]);
                double total = 0;
                for (double t : times) total += t;
                print(@{@"kind" : @"compile", @"wallMs" : @(total), @"eachMs" : numbers(times),
                        @"packageBytes" : @(folderBytes(args[1])), @"compiledBytes" : @(folderBytes(args[2])),
                        @"memoryAtStart" : before, @"memory" : memory()});
                return 0;
            }
            if (args.size() == 3 && args[0] == "plan") {
                std::cout << computePlan(args[1], parseUnits(args[2])) << '\n';
                return 0;
            }
            if ((args.size() == 5 || args.size() == 6) && args[0] == "compare")
                return compare(args[1], args[2], parseUnits(args[3]), readPCM(args[4]), args.size() == 6 ? std::stod(args[5]) : 20);
            if ((args.size() == 6 || args.size() == 7) && args[0] == "run" && (args[5] == "realtime" || args[5] == "fast"))
                return run(args[1], args[2], args[3], readPCM(args[4]), args[5] == "realtime",
                           args.size() == 7 ? std::clamp(std::stoi(args[6]), 1, 100) : 1);
            std::cerr << "usage: coreml-asr restore|compile|plan|compare|run ... (see apple/CoreMLEncoder/README.md)\n";
            return 2;
        } catch (const std::exception& error) {
            std::cerr << "coreml-asr: " << error.what() << '\n';
            return 1;
        }
    }
}
