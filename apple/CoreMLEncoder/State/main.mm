// Command line experiment for the stateful encoder. Prints JSON.
//
//   coreml-state compile <package folder> <new compiled folder>
//   coreml-state plan <compiled> <cpu|ane|all|gpu>
//   coreml-state compare <data> <compiled> <cpu|ane|all|gpu> <pcm> [seconds] [fresh|masked]
//   coreml-state run <data> <native|cpu|ane|all|gpu> <compiled or -> <pcm> <realtime|fast> [passes] [fresh|masked]
#include "Benchmark.h"
#include "CoreMLState.h"
#include "SegmentRecognizer.h"

#import <Foundation/Foundation.h>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>

namespace {

using Reset = CoreMLState::Reset;
constexpr int kBlocks = 24;

void require(bool ok, const std::string& reason) {
    if (!ok) throw std::runtime_error(reason);
}

void print(NSDictionary* value) {
    NSError* error = nil;
    NSData* data = [NSJSONSerialization dataWithJSONObject:value options:NSJSONWritingPrettyPrinted | NSJSONWritingSortedKeys error:&error];
    require(data != nil, "cannot write JSON");
    std::cout.write(static_cast<const char*>(data.bytes), std::streamsize(data.length)) << std::endl;
}

Reset parseReset(const std::string& name) {
    if (name == "fresh") return Reset::fresh;
    require(name == "masked", "unknown reset: " + name);
    return Reset::masked;
}

// Stops a run that would measure other compute units than its name says.
void requireUnits(const CoreMLState& state, const std::string& route) {
    const auto actual = state.allowedUnits();
    require(actual == route, "the model was loaded for " + actual + ", not for " + route);
}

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

int run(const std::vector<std::string>& args) {
    const std::string &route = args[2], &compiled = args[3];
    const auto pcm = readPCM(args[4]);
    BenchmarkOptions options;
    options.data = args[1];
    options.realtime = args[5] == "realtime";
    options.passes = args.size() > 6 ? std::clamp(std::stoi(args[6]), 1, 100) : 1;
    const std::string resetName = args.size() > 7 ? args[7] : "fresh";
    const auto reset = parseReset(resetName);
    // The state refers to the model, which runBenchmark owns. So only the benchmark
    // keeps the state alive. allowed is the setting of the model that was loaded.
    std::weak_ptr<CoreMLState> state;
    std::string allowed;
    if (route == "native") {
        options.route = route;
    } else {
        const auto units = parseUnits(route);
        options.route = "state-" + route + "-" + resetName;
        // Both run after this block has ended. Copy everything except the results.
        options.custom.load = [&state, &allowed, route, compiled, units, reset](const LSTModel* model, const Step& step) {
            auto loaded = std::make_shared<CoreMLState>(compiled, units, dataSources(), segmentModel(model), reset, step);
            allowed = loaded->allowedUnits();
            requireUnits(*loaded, route);
            state = loaded;
            return loaded;
        };
        options.custom.open = [&state](const LSTModel* model) {
            auto loaded = state.lock();
            require(bool(loaded), "the Core ML state is not loaded");
            return openGroupRecognizer(model, std::make_shared<Encoder>(std::move(loaded), segmentModel(model)));
        };
    }
    NSMutableDictionary* report = [runBenchmark(options, pcm) mutableCopy];
    if (!allowed.empty()) report[@"allowedUnits"] = @(allowed.c_str());
    print(report);
    if ([report[@"complete"] boolValue]) return 0;
    std::cerr << "coreml-state: " << [report[@"error"] UTF8String] << '\n';
    return 3;
}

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

// Gives Core ML and the CPU engine the same block input for every group. Each
// has its own history. The CPU result goes on to the decoder.
struct Comparison final : asr::EncoderGroup {
    static constexpr int kBucket = 160; // Rows, 6.4 seconds.
    std::shared_ptr<CoreMLState> state;
    std::unique_ptr<asr::EncoderGroup> reference, rest;
    std::vector<std::vector<float>> outputs; // Of Core ML, for each utterance.
    std::vector<Error> errors;               // By position in the utterance.

    Comparison(std::shared_ptr<CoreMLState> s, const asr::Model& model)
        : state(std::move(s)), reference(asr::nativeBlocks(model, 0, state->blocks())) {
        if (state->blocks() < kBlocks) rest = asr::nativeBlocks(model, state->blocks(), kBlocks);
    }
    void run(asr::Matrix& x, int previous) override {
        if (previous == 0) outputs.emplace_back();
        asr::Matrix actual = x;
        state->run(actual, previous);
        outputs.back().insert(outputs.back().end(), actual.data.begin(), actual.data.end());
        reference->run(x, previous);
        const auto bucket = size_t(previous / kBucket);
        if (errors.size() <= bucket) errors.resize(bucket + 1);
        errors[bucket].add(x, actual);
        if (rest) rest->run(x, previous);
    }
};

// Three utterances: the first half, everything, and the first half again. The
// last one follows a longer one, so an old row that stays visible changes it.
int compare(const std::vector<std::string>& args) {
    const double wanted = args.size() > 5 ? std::stod(args[5]) : 20;
    require(std::isfinite(wanted), "the seconds must be a finite number");
    const double seconds = std::clamp(wanted, 2., 47.);
    const auto reset = parseReset(args.size() > 6 ? args[6] : "fresh");
    auto pcm = readPCM(args[4]);
    pcm.resize(std::min(pcm.size(), size_t(seconds * 16000)));
    auto model = openModel(args[1]);
    auto state = std::make_shared<CoreMLState>(args[2], parseUnits(args[3]), dataSources(), segmentModel(model.get()), reset);
    requireUnits(*state, args[3]);
    auto comparison = std::make_shared<Comparison>(state, segmentModel(model.get()));
    RecognizerHandle recognizer(openGroupRecognizer(model.get(), comparison), lst_recognizer_close);
    require(bool(recognizer), "cannot open the recognizer");
    for (const size_t count : {pcm.size() / 2, pcm.size(), pcm.size() / 2}) {
        // One second at a time, to stop if the decoder is full.
        for (size_t at = 0; at < count; at += 16000) {
            require(!lst_recognizer_needs_boundary(recognizer.get()), "the utterance is too long for the decoder");
            require(lst_recognizer_push(recognizer.get(), pcm.data() + at, std::min<size_t>(16000, count - at)) != nullptr,
                    "comparison failed: " + state->lastError());
        }
        require(lst_recognizer_finish(recognizer.get()) != nullptr, "comparison failed: " + state->lastError());
    }
    const auto& outputs = comparison->outputs;
    require(outputs.size() == 3 && !outputs[0].empty() && outputs[0].size() == outputs[2].size(), "unexpected utterances");
    double change = 0;
    for (size_t i = 0; i < outputs[0].size(); ++i) change = std::max(change, std::abs(double(outputs[0][i]) - outputs[2][i]));
    NSMutableArray* positions = [NSMutableArray new];
    for (size_t i = 0; i < comparison->errors.size(); ++i) {
        NSMutableDictionary* item = [comparison->errors[i].json() mutableCopy];
        item[@"fromRow"] = @(i * Comparison::kBucket);
        [positions addObject:item];
    }
    const auto stats = state->takeStats();
    require(!stats.groupMs.empty(), "Core ML was not used");
    print(@{@"kind" : @"numerical comparison with CPU inputs, no transcript", @"settings" : @(state->settings().c_str()),
            @"audioSeconds" : @(double(pcm.size()) / 16000), @"predictions" : @(stats.predictions), @"states" : @(stats.states),
            @"allowedUnits" : @(state->allowedUnits().c_str()), @"firstGroupPredictMs" : @(stats.groupMs.front()),
            @"groupPredictMs" : summary(stats.groupMs), // Includes the first group.
            @"byPosition" : positions, @"sameAfterReset" : @(change == 0), @"largestChangeAfterReset" : @(change)});
    return change == 0 ? 0 : 3;
}

} // namespace

int main(int argc, char** argv) {
    @autoreleasepool {
        const std::vector<std::string> args(argv + 1, argv + argc);
        try {
            const auto command = args.empty() ? "" : args[0];
            if (args.size() == 3 && command == "compile") {
                print(@{@"kind" : @"compile", @"wallMs" : @(compileState(args[1], args[2])), @"memory" : processMemory()});
                return 0;
            }
            if (args.size() == 3 && command == "plan") {
                std::cout << planState(args[1], parseUnits(args[2])) << '\n';
                return 0;
            }
            if (args.size() >= 5 && args.size() <= 7 && command == "compare") return compare(args);
            if (args.size() >= 6 && args.size() <= 8 && command == "run" && (args[5] == "realtime" || args[5] == "fast")) return run(args);
            std::cerr << "usage: coreml-state compile|plan|compare|run ... (see apple/CoreMLEncoder/State/README.md)\n";
            return 2;
        } catch (const std::exception& error) {
            std::cerr << "coreml-state: " << error.what() << '\n';
            return 1;
        }
    }
}
