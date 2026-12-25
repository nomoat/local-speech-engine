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
#include "Benchmark.h"
#include "PackageRestore.h"
#include "SegmentRecognizer.h"

#import <Foundation/Foundation.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>

namespace {

using Clock = std::chrono::steady_clock;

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

int run(const BenchmarkOptions& options, const Samples& pcm) {
    NSDictionary* report = runBenchmark(options, pcm);
    print(report);
    if ([report[@"complete"] boolValue]) return 0;
    std::cerr << "coreml-asr: " << [report[@"error"] UTF8String] << '\n';
    return 3;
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
    auto coreML = std::make_shared<CoreMLSegments>(compiled, units, dataSources());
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
                NSDictionary* before = processMemory();
                const double cpu = processCPUMs();
                const auto start = Clock::now();
                const auto r = restorePackages(args[1], args[2], args[3], args[4]);
                print(@{@"kind" : @"restore", @"wallMs" : @(ms(Clock::now() - start)), @"processCPUMs" : @(processCPUMs() - cpu),
                        @"verifyMs" : @(r.verifyMs), @"assembleMs" : @(r.assembleMs), @"writeMs" : @(r.writeMs),
                        @"supplementBytes" : @(r.supplementBytes), @"restoredBytes" : @(r.restoredBytes), @"reusedBytes" : @(r.reusedBytes),
                        @"files" : @(r.files), @"matrices" : @(r.matrices), @"memoryAtStart" : before, @"memory" : processMemory()});
                return 0;
            }
            if (args.size() == 3 && args[0] == "compile") {
                NSDictionary* before = processMemory();
                const auto times = compileSegments(args[1], args[2]);
                double total = 0;
                for (double t : times) total += t;
                print(@{@"kind" : @"compile", @"wallMs" : @(total), @"eachMs" : numbers(times),
                        @"packageBytes" : @(folderBytes(args[1])), @"compiledBytes" : @(folderBytes(args[2])),
                        @"memoryAtStart" : before, @"memory" : processMemory()});
                return 0;
            }
            if (args.size() == 3 && args[0] == "plan") {
                std::cout << computePlan(args[1], parseUnits(args[2])) << '\n';
                return 0;
            }
            if ((args.size() == 5 || args.size() == 6) && args[0] == "compare")
                return compare(args[1], args[2], parseUnits(args[3]), readPCM(args[4]), args.size() == 6 ? parseSeconds(args[5]) : 20);
            if ((args.size() == 6 || args.size() == 7) && args[0] == "run" && (args[5] == "realtime" || args[5] == "fast"))
                return run({args[1], args[2], args[3], args[5] == "realtime",
                            args.size() == 7 ? std::clamp(std::stoi(args[6]), 1, 100) : 1, {}}, readPCM(args[4]));
            std::cerr << "usage: coreml-asr restore|compile|plan|compare|run ... (see apple/CoreMLEncoder/README.md)\n";
            return 2;
        } catch (const std::exception& error) {
            std::cerr << "coreml-asr: " << error.what() << '\n';
            return 1;
        }
    }
}
