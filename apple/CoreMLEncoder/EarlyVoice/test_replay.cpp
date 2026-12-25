// EncoderGroup::rebuild against the plain way, one group at a time through all
// blocks, with the real CPU encoder and real inputs. Prints no text.
//
// usage: early-voice-replay-tests <data folder> <mono PCM16, 16 kHz, at least 40 s>
//        early-voice-replay-tests <...> benchmark [rounds, 8 without the argument]
//
// The first form checks the values and measures nothing. The second measures and
// checks nothing, so do not use it with a sanitizer.
#include "SegmentRecognizer.h"
#include "worker_tuning.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <limits>
#include <mach/mach.h>
#include <sys/resource.h>

namespace {

constexpr int kGroup = 4, kBlocks = 24, kParts = 16; // Keys and values of eight heads.
constexpr size_t kGroupValues = size_t(kGroup) * asr::kAcoustic;
using Encoder = std::unique_ptr<asr::EncoderGroup>;

int failures = 0;
void check(bool ok, const char* name, int groups, int workers) {
    if (ok) return;
    ++failures;
    std::printf("FAILED %s, %d groups, %d workers\n", name, groups, workers);
}

struct Capture final : asr::EncoderGroup {
    Encoder encoder;
    std::vector<float>& inputs;
    Capture(Encoder e, std::vector<float>& to) : encoder(std::move(e)), inputs(to) {}
    void run(asr::Matrix& x, int previous) override {
        inputs.insert(inputs.end(), x.data.begin(), x.data.end());
        encoder->run(x, previous);
    }
};

Encoder open(const LSTModel* model) { return asr::nativeBlocks(segmentModel(model), 0, kBlocks); }

asr::Matrix group(const std::vector<float>& inputs, int index) {
    asr::Matrix x(kGroup, asr::kAcoustic);
    std::copy_n(inputs.begin() + ptrdiff_t(index * kGroupValues), kGroupValues, x.data.begin());
    return x;
}

bool same(const float* a, const float* b, size_t count) { return std::memcmp(a, b, count * sizeof(float)) == 0; }

// Only the rows that were written. The others have no defined value.
bool sameHistory(const asr::EncoderGroup& a, const asr::EncoderGroup& b, int rows) {
    constexpr size_t part = size_t(asr::AcousticState::kRows) * 128;
    for (int block = 0; block < kBlocks; ++block)
        for (int i = 0; i < kParts; ++i)
            if (!same(a.historyForTest(block) + i * part, b.historyForTest(block) + i * part, size_t(rows) * 128)) return false;
    return true;
}

void compare(const LSTModel* model, const std::vector<float>& inputs) {
    constexpr int kLast = 200; // 800 rows, and one more group after them.
    const auto reference = open(model);
    std::vector<asr::Matrix> outputs;
    for (int i = 0; i <= kLast; ++i) {
        outputs.push_back(group(inputs, i));
        reference->run(outputs.back(), i * kGroup);
    }
    // Used again and again, so that an old history is always in the way.
    const auto encoder = open(model);
    for (const int groups : {200, 0, 1, 2, 3, 15, 16, 17, 31, 32, 33, 94, 156, 199}) {
        for (const int workers : {1, 2, 4}) {
            for (const bool waiting : {false, true}) { // The recognizer can call it either way.
                std::vector<float> copy(inputs.begin(), inputs.begin() + ptrdiff_t(groups * kGroupValues));
                asr::catchingUp = waiting;
                check(encoder->rebuild(copy.data(), groups * kGroup, workers), "is supported", groups, workers);
                check(asr::catchingUp == waiting, "keeps the policy of the thread", groups, workers);
                asr::catchingUp = false;
                check(sameHistory(*reference, *encoder, groups * kGroup), "same history", groups, workers);
                auto next = group(inputs, groups);
                encoder->run(next, groups * kGroup);
                check(same(next.data.data(), outputs[size_t(groups)].data.data(), kGroupValues), "same next output", groups, workers);
                check(sameHistory(*reference, *encoder, (groups + 1) * kGroup), "same history after the next group", groups, workers);
            }
        }
        std::printf("checked %d groups\n", groups);
        std::fflush(stdout);
    }
}

template <typename Body> bool throws(Body body) {
    try {
        body();
        return false;
    } catch (const std::exception&) {
        return true;
    }
}

void failuresOfRebuild(const LSTModel* model, const std::vector<float>& inputs) {
    const auto encoder = open(model), reference = open(model);
    constexpr int groups = 20;
    for (int i = 0; i < groups; ++i) {
        auto x = group(inputs, i);
        reference->run(x, i * kGroup);
    }
    const auto copy = [&] { return std::vector<float>(inputs.begin(), inputs.begin() + ptrdiff_t(groups * kGroupValues)); };
    auto values = copy();
    check(throws([&] { encoder->rebuild(values.data(), 3, 4); }), "refuses a part of a group", 0, 4);
    check(throws([&] { encoder->rebuild(values.data(), -4, 4); }), "refuses a negative length", 0, 4);
    check(throws([&] { encoder->rebuild(values.data(), asr::AcousticState::kRows + 4, 4); }), "refuses too many rows", 0, 4);
    for (const int workers : {1, 2, 4}) {
        for (const int at : {1, 7, 21, 23 * groups + 5}) { // First, same tile, next block, last block.
            values = copy();
            asr::rebuildFaultForTest = at;
            check(throws([&] { encoder->rebuild(values.data(), groups * kGroup, workers); }), "reports a failure on any thread", groups, workers);
            check(!asr::catchingUp, "keeps the policy after a failure", groups, workers);
            asr::rebuildFaultForTest = 0;
            values = copy();
            encoder->rebuild(values.data(), groups * kGroup, workers);
            check(sameHistory(*reference, *encoder, groups * kGroup), "works again after a failure", groups, workers);
        }
    }
}

double processCPU() {
    rusage usage{};
    getrusage(RUSAGE_SELF, &usage);
    const auto seconds = [](const timeval& t) { return double(t.tv_sec) + double(t.tv_usec) / 1e6; };
    return seconds(usage.ru_utime) + seconds(usage.ru_stime);
}

double footprint() {
    task_vm_info_data_t info{};
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, reinterpret_cast<task_info_t>(&info), &count) != KERN_SUCCESS) return 0;
    return double(info.phys_footprint) / (1 << 20);
}

struct Result {
    double wallMs, cpuMs, footprintMiB; // The last one after it, with the history.
};

// As after a failure: the history is new, and opening it counts.
Result measure(const LSTModel* model, const std::vector<float>& inputs, int groups, int workers) {
    std::vector<float> copy(inputs.begin(), inputs.begin() + ptrdiff_t(groups * kGroupValues));
    const double cpu = processCPU();
    const auto start = std::chrono::steady_clock::now();
    const auto encoder = open(model);
    if (workers) {
        encoder->rebuild(copy.data(), groups * kGroup, workers);
    } else {
        asr::catchingUp = true;
        for (int i = 0; i < groups; ++i) {
            auto x = group(copy, i);
            encoder->run(x, i * kGroup);
        }
        asr::catchingUp = false;
    }
    const double wall = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    return {wall, (processCPU() - cpu) * 1000, footprint()};
}

void benchmark(const LSTModel* model, const std::vector<float>& inputs, int rounds) {
    struct Way {
        const char* name;
        int workers; // Zero is one group at a time.
    };
    constexpr Way ways[] = {{"one by one", 0}, {"1 worker", 1}, {"2 workers", 2}, {"4 workers, default", 4}};
    constexpr int count = int(std::size(ways));
    measure(model, inputs, 31, 0); // Also lets the engine choose its threads for the first way.
    for (const auto& way : ways) measure(model, inputs, 31, way.workers);
    std::printf("the plain way splits a projection over %d threads\n", asr::workerCount());
    std::printf("%7s %6s  %-20s %9s %9s %9s %9s %14s\n", "seconds", "groups", "way", "median ms", "min ms", "max ms", "CPU ms", "footprint MiB");
    for (const int groups : {31, 94, 156, 186}) {
        std::vector<Result> results[size_t(count)];
        // Every second round goes backwards, and 8 rounds give each way each place
        // equally often.
        for (int round = 0; round < rounds; ++round) {
            for (int i = 0; i < count; ++i) {
                const int slot = (round / 2 + (round % 2 ? count - 1 - i : i)) % count;
                results[slot].push_back(measure(model, inputs, groups, ways[slot].workers));
            }
        }
        for (int i = 0; i < count; ++i) {
            const auto sorted = [&](double Result::*value) {
                std::vector<double> values;
                for (const auto& result : results[i]) values.push_back(result.*value);
                std::sort(values.begin(), values.end());
                return values;
            };
            const auto middle = [](const std::vector<double>& v) { return (v[(v.size() - 1) / 2] + v[v.size() / 2]) / 2; };
            const auto wall = sorted(&Result::wallMs);
            std::printf("%7.2f %6d  %-20s %9.1f %9.1f %9.1f %9.1f %14.1f\n", groups * 0.16, groups, ways[i].name, middle(wall), wall.front(),
                        wall.back(), middle(sorted(&Result::cpuMs)), middle(sorted(&Result::footprintMiB)));
        }
        std::fflush(stdout);
    }
}

} // namespace

int main(int argc, char** argv) {
    const bool measures = argc >= 4 && std::strcmp(argv[3], "benchmark") == 0;
    const int rounds = argc == 5 ? std::atoi(argv[4]) : 8;
    if (argc < 3 || argc > 5 || (argc > 3 && !measures) || rounds < 1 || rounds > 100) {
        std::fprintf(stderr, "usage: %s <data folder> <pcm> [benchmark [rounds]]\n", argv[0]);
        return 2;
    }
    const std::shared_ptr<LSTModel> model(lst_model_open(argv[1], nullptr, nullptr), lst_model_close);
    constexpr size_t kSamples = 36 * 16000; // More than the 201 groups needed here.
    std::vector<int16_t> samples(kSamples);
    std::ifstream file(argv[2], std::ios::binary);
    if (!model || !file.read(reinterpret_cast<char*>(samples.data()), std::streamsize(kSamples * 2))) {
        std::fprintf(stderr, "cannot open the data, or the audio is too short\n");
        return 2;
    }
    std::vector<float> inputs;
    {
        const std::unique_ptr<LSTRecognizer, decltype(&lst_recognizer_close)> recognizer(
            openGroupRecognizer(model.get(), std::make_shared<Capture>(open(model.get()), inputs)), lst_recognizer_close);
        if (!recognizer || !lst_recognizer_push(recognizer.get(), samples.data(), samples.size())) {
            std::fprintf(stderr, "cannot read the inputs of the encoder\n");
            return 2;
        }
    }
    if (inputs.size() < 201 * kGroupValues) {
        std::fprintf(stderr, "too few inputs\n");
        return 2;
    }
    if (measures) {
        benchmark(model.get(), inputs, rounds);
        return 0;
    }
    compare(model.get(), inputs);
    failuresOfRebuild(model.get(), inputs);
    std::printf("%s\n", failures ? "FAILED" : "PASSED");
    return failures ? 1 : 0;
}
