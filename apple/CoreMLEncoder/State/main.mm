// Command line experiment for the stateful encoder. Prints JSON.
//
//   coreml-state restore <data> <supplement> <expected SHA-256> <new package folder>
//   coreml-state compile <package folder> <new compiled folder>
//   coreml-state plan <compiled> <cpu|ane|all|gpu>
//   coreml-state compare <data> <compiled> <cpu|ane|all|gpu> <pcm> [seconds] [fresh|masked]
//   coreml-state probe <data> <compiled> <cpu|ane|all|gpu> <fresh|masked>
//   coreml-state run <data> <native|cpu|ane|all|gpu> <compiled or -> <pcm> <realtime|fast> [passes] [fresh|masked]
#include "Benchmark.h"
#include "PackageRestore.h"
#include "SegmentRecognizer.h"
#include "StateEngine.h"

#import <Foundation/Foundation.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <iostream>
#include <stdexcept>
#include <utility>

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

int run(const std::vector<std::string>& args) {
    const std::string &route = args[2], &compiled = args[3];
    const auto pcm = readPCM(args[4]);
    BenchmarkOptions options;
    options.data = args[1];
    options.realtime = args[5] == "realtime";
    options.passes = args.size() > 6 ? std::clamp(std::stoi(args[6]), 1, 100) : 1;
    const std::string resetName = args.size() > 7 ? args[7] : "fresh";
    const auto reset = parseReset(resetName);
    StateEngine state;
    if (route == "native") {
        options.route = route;
    } else {
        state = stateEngine(compiled, route, reset);
        options.route = "state-" + route + "-" + resetName;
        options.custom = state.engine;
    }
    NSMutableDictionary* report = [runBenchmark(options, pcm) mutableCopy];
    if (state.info) report[@"state"] = describe(*state.info);
    print(report);
    if ([report[@"complete"] boolValue]) return 0;
    std::cerr << "coreml-state: " << [report[@"error"] UTF8String] << '\n';
    return 3;
}

// FNV-1a of the bytes, to compare the outputs of two processes.
uint64_t hashOf(const std::vector<float>& values, uint64_t hash = 0xcbf29ce484222325ull) {
    const auto* bytes = reinterpret_cast<const uint8_t*>(values.data());
    for (size_t i = 0; i < values.size() * sizeof(float); ++i) hash = (hash ^ bytes[i]) * 0x100000001b3ull;
    return hash;
}
NSString* hex(uint64_t value) { return [NSString stringWithFormat:@"%016llx", (unsigned long long)value]; }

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
    const double seconds = std::clamp(args.size() > 5 ? parseSeconds(args[5]) : 20., 2., 47.);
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
            @"byPosition" : positions, @"sameAfterReset" : @(change == 0), @"largestChangeAfterReset" : @(change),
            @"cache" : @(state->layout().cache.c_str()), @"historyClears" : @(stats.clears),
            // Of all Core ML outputs. fresh and masked must give the same value.
            @"outputsFNV1a" : hex(hashOf(outputs[2], hashOf(outputs[1], hashOf(outputs[0]))))});
    return change == 0 ? 0 : 3;
}

// The same made-up input for group g of every utterance: values from -1 to 1.
// It is not speech, so this only shows if the history is handled exactly.
asr::Matrix groupInput(int group) {
    asr::Matrix x(4, asr::kAcoustic);
    uint32_t seed = 0x9E3779B9u * uint32_t(group + 1);
    for (float& value : x.data) {
        seed = seed * 1664525u + 1013904223u;
        value = float(int32_t(seed >> 8) - (1 << 23)) / float(1 << 23);
    }
    return x;
}

// Utterances of several lengths in one process, with refused groups between
// them, and no audio. Three kinds of checks, named in "about":
//   input     a bad value is refused before any prediction,
//   position  a group at a wrong place is refused before any prediction, also
//             the right place after a failure. Both count only if the encoder
//             itself refused, with the exception type of that reason, and
//             asked Core ML for nothing,
//   history   every output equals, bit for bit, that of the same groups in a
//             first utterance. A row that stays visible, is lost, or is not
//             finite changes it. Only this kind is about the stored history.
int probe(const std::vector<std::string>& args) {
    auto model = openModel(args[1]);
    const auto reset = parseReset(args[4]);
    CoreMLState state(args[2], parseUnits(args[3]), dataSources(), segmentModel(model.get()), reset);
    requireUnits(state, args[3]);
    const bool append = state.layout().cache == "append";
    const int rows = state.rows(), full = rows / 4, brief = std::min(6, full), middle = std::max(brief, full / 2);

    uint64_t predictions = 0, resets = 0, missed = 0;
    // Adds the counters of the encoder. Returns the predictions that were asked
    // of Core ML since the last call, also those that failed.
    const auto count = [&] {
        const auto stats = state.takeStats();
        predictions += stats.predictions;
        resets += append ? stats.clears : stats.states;
        missed += stats.missedBackings;
        return stats.attempts;
    };
    // What the encoder must do, counted here: an utterance starts at position
    // zero, and it needs an empty history if the last group failed.
    uint64_t starts = 0, startsWithoutHistory = 0;
    bool usable = false;
    const auto run = [&](asr::Matrix& x, int previous) {
        const bool before = std::exchange(usable, false);
        if (previous == 0) {
            ++starts;
            startsWithoutHistory += !before;
        }
        state.run(x, previous);
        usable = true;
    };
    // Groups 0 to count - 1 of a new utterance.
    const auto utter = [&](int groups) {
        std::vector<float> outputs;
        for (int group = 0; group < groups; ++group) {
            auto x = groupInput(group);
            run(x, 4 * group);
            outputs.insert(outputs.end(), x.data.begin(), x.data.end());
        }
        return outputs;
    };
    const auto startsWith = [](const std::vector<float>& all, const std::vector<float>& part) {
        return !part.empty() && all.size() >= part.size() && std::memcmp(all.data(), part.data(), part.size() * sizeof(float)) == 0;
    };
    // True if the encoder itself refused the group, for the expected reason, and
    // asked Core ML for nothing. Any other failure, such as an error or an
    // exception of the model, is not a refusal and is listed.
    NSMutableArray* otherFailures = [NSMutableArray new];
    const auto refusedAs = [&](const asr::Matrix& input, int previous, bool badInput) {
        count();
        bool expected = false;
        try {
            auto x = input;
            run(x, previous);
            [otherFailures addObject:@"a group that had to be refused was accepted"];
        } catch (const BadEncoderInput& failure) {
            expected = badInput;
            if (!expected) [otherFailures addObject:@(failure.what())];
        } catch (const BadEncoderPosition& failure) {
            expected = !badInput;
            if (!expected) [otherFailures addObject:@(failure.what())];
        } catch (const std::exception& failure) {
            [otherFailures addObject:@(failure.what())];
        }
        const auto asked = count();
        if (expected && asked) [otherFailures addObject:@"a refused group still reached Core ML"];
        return expected && asked == 0;
    };
    const auto refused = [&](const asr::Matrix& input, int previous) { return refusedAs(input, previous, false); };
    NSMutableArray* checks = [NSMutableArray new];
    NSMutableDictionary* failed = [@{@"input" : @0, @"position" : @0, @"history" : @0} mutableCopy];
    const auto check = [&](NSString* about, NSString* name, bool ok) {
        [checks addObject:@{@"about" : about, @"check" : name, @"passed" : @(ok)}];
        if (!ok) failed[about] = @([failed[about] intValue] + 1);
    };

    // A failure here is not a check: without these two there is nothing to compare.
    const auto first = utter(brief);
    const auto longest = utter(full); // Uses the first and the last row of the history.
    check(@"history", @"a full utterance after a short one starts with the same outputs", startsWith(longest, first));
    check(@"position", @"a group after the last row is refused", refused(groupInput(full), 4 * full));
    check(@"history", @"a short utterance after a full one and a refused group is the same", utter(brief) == first);

    // No history is usable after the first of these, so the others also show
    // that a wrong position is found before the history is looked at.
    check(@"position", @"a negative position is refused", refused(groupInput(0), -4) && refused(groupInput(0), -1));
    check(@"position", @"a position inside a group is refused", refused(groupInput(0), 2) && refused(groupInput(1), 5));
    check(@"position", @"the last group without the rows before it is refused", refused(groupInput(full - 1), rows - 4));
    check(@"position", @"a position far outside is refused", refused(groupInput(0), rows) && refused(groupInput(0), std::numeric_limits<int>::max() - 3));
    check(@"history", @"a short utterance after wrong positions is the same", utter(brief) == first);

    auto x = groupInput(0);
    run(x, 0);
    check(@"position", @"a group that skips rows is refused", refused(groupInput(2), 8));
    check(@"position", @"the skipped group is refused after that failure", refused(groupInput(1), 4));
    check(@"history", @"a short utterance after a skipped group is the same", utter(brief) == first);

    // Injected faults of the input. The encoder must refuse them itself, on
    // every backend, and must not go on with that utterance.
    const float infinity = std::numeric_limits<float>::infinity();
    const std::pair<NSString*, float> faults[] = {{@"a value that is not a number", std::numeric_limits<float>::quiet_NaN()},
                                                  {@"plus infinity", infinity},
                                                  {@"minus infinity", -infinity},
                                                  {@"a finite value above the Float16 range", 1e30f},
                                                  {@"a finite value below the Float16 range", -1e30f}};
    int place = 0;
    for (const auto& [name, value] : faults) {
        for (int group = 0; group < 2; ++group) {
            x = groupInput(group);
            run(x, 4 * group);
        }
        auto bad = groupInput(2);
        // The first, the last and a middle value in turn.
        bad.data[size_t(place++ % 3) * (bad.data.size() - 1) / 2] = value;
        check(@"input", [NSString stringWithFormat:@"a group with %@ is refused before a prediction", name], refusedAs(bad, 8, true));
        check(@"position", [NSString stringWithFormat:@"the utterance cannot go on after %@", name], refused(groupInput(2), 8));
        check(@"history", [NSString stringWithFormat:@"a short utterance after %@ is the same", name], utter(brief) == first);
    }

    check(@"history", @"a half utterance is the start of the full one", startsWith(longest, utter(middle)));
    check(@"history", @"a second full utterance is the same", utter(full) == longest);
    count();
    // masked keeps the history between utterances. fresh empties it for each one.
    const uint64_t expected = reset == Reset::masked ? startsWithoutHistory : starts;
    check(@"history", @"the history was emptied exactly when it had to be", resets == expected);

    const bool passed = [failed[@"input"] intValue] + [failed[@"position"] intValue] + [failed[@"history"] intValue] == 0;
    print(@{@"kind" : @"history probe with made-up input, no audio and no transcript", @"settings" : @(state.settings().c_str()),
            @"cache" : @(state.layout().cache.c_str()), @"reset" : @(args[4].c_str()), @"allowedUnits" : @(state.allowedUnits().c_str()),
            @"rows" : @(rows), @"groupsOfAFullUtterance" : @(full), @"predictions" : @(predictions),
            // New Core ML states, or clearings of a history that the encoder owns.
            @"resets" : @(resets), @"expectedResets" : @(expected), @"utterancesStarted" : @(starts),
            @"missedOutputBackings" : @(missed), @"checks" : checks, @"failedChecks" : failed, @"passed" : @(passed),
            // Reasons of failures that were not the expected refusal. Empty in a pass.
            @"otherFailures" : otherFailures,
            // Of the full utterance. fresh and masked must give the same value.
            @"outputsFNV1a" : hex(hashOf(longest))});
    return passed ? 0 : 3;
}

} // namespace

int main(int argc, char** argv) {
    @autoreleasepool {
        const std::vector<std::string> args(argv + 1, argv + argc);
        try {
            const auto command = args.empty() ? "" : args[0];
            if (args.size() == 5 && command == "restore") {
                const auto r = restorePackages(args[1], args[2], args[3], args[4], {}, SupplementKind::state);
                print(@{@"kind" : @"restore", @"verifyMs" : @(r.verifyMs), @"assembleMs" : @(r.assembleMs), @"writeMs" : @(r.writeMs),
                        @"supplementBytes" : @(r.supplementBytes), @"restoredBytes" : @(r.restoredBytes), @"reusedBytes" : @(r.reusedBytes),
                        @"files" : @(r.files), @"matrices" : @(r.matrices), @"memory" : processMemory()});
                return 0;
            }
            if (args.size() == 3 && command == "compile") {
                print(@{@"kind" : @"compile", @"wallMs" : @(compileState(args[1], args[2])), @"memory" : processMemory()});
                return 0;
            }
            if (args.size() == 3 && command == "plan") {
                std::cout << planState(args[1], parseUnits(args[2])) << '\n';
                return 0;
            }
            if (args.size() >= 5 && args.size() <= 7 && command == "compare") return compare(args);
            if (args.size() == 5 && command == "probe") return probe(args);
            if (args.size() >= 6 && args.size() <= 8 && command == "run" && (args[5] == "realtime" || args[5] == "fast")) return run(args);
            std::cerr << "usage: coreml-state restore|compile|plan|compare|probe|run ... (see apple/CoreMLEncoder/State/README.md)\n";
            return 2;
        } catch (const std::exception& error) {
            std::cerr << "coreml-state: " << error.what() << '\n';
            return 1;
        }
    }
}
