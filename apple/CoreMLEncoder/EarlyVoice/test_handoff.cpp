// Deterministic tests of Handoff with the real recognizer and no Core ML. The
// accelerator is the CPU encoder itself, so every text must equal the plain CPU
// engine exactly, wherever the switch happens. Prints no text.
//
// usage: early-voice-tests <data folder> <mono PCM16, 16 kHz, at least 40 s> [part of a test name]
#include "Handoff.h"
#include "SegmentRecognizer.h"

#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <limits>
#include <span>
#include <thread>

using namespace std::chrono_literals;
using early::Cause;
using early::Handoff;
using Clock = std::chrono::steady_clock;
using Audio = std::span<const int16_t>;
using Output = std::vector<std::string>; // The new text of each call.
using Recognizer = std::unique_ptr<LSTRecognizer, decltype(&lst_recognizer_close)>;

namespace {

int failures = 0;
const char* current = "";
#define CHECK(condition) check(condition, #condition, __LINE__)
void check(bool ok, const char* text, int line) {
    if (ok) return;
    ++failures;
    std::printf("FAILED %s, line %d: %s\n", current, line, text);
}

template <typename Condition> bool waitFor(Condition condition, std::chrono::seconds limit = 20s) {
    for (const auto end = Clock::now() + limit; Clock::now() < end; std::this_thread::sleep_for(1ms))
        if (condition()) return true;
    return condition();
}

class Gate {
    std::mutex mutex;
    std::condition_variable changed;
    bool isOpen = false;

public:
    std::atomic<bool> reached{false};
    void wait() {
        reached = true;
        std::unique_lock lock(mutex);
        changed.wait(lock, [&] { return isOpen; });
    }
    void open() {
        const std::lock_guard lock(mutex);
        isOpen = true;
        changed.notify_all();
    }
};

std::shared_ptr<LSTModel> model;

struct Plan {
    int failAt = -1, stallAt = -1; // Numbers of the prediction, from zero.
    bool blockPreparation = false, failPreparation = false;
    Gate preparation, prediction;
    std::atomic<int> calls{0}, alive{0}, made{0};
    std::atomic<bool> modelGone{false}, releasedAfterModel{false};
};

struct Fake final : early::Accelerator {
    std::shared_ptr<Plan> plan;
    std::shared_ptr<LSTModel> owner;
    std::unique_ptr<asr::EncoderGroup> encoder;
    Fake(std::shared_ptr<Plan> p, std::shared_ptr<LSTModel> m)
        : plan(std::move(p)), owner(std::move(m)), encoder(asr::nativeBlocks(segmentModel(owner.get()), 0, 24)) {
        ++plan->alive;
        ++plan->made;
    }
    ~Fake() override {
        if (plan->modelGone) plan->releasedAfterModel = true;
        --plan->alive;
    }
    int rows() const override { return 800; }
    void run(asr::Matrix& x, int previous) override {
        const int call = plan->calls++;
        if (call == plan->failAt) {
            std::fill(x.data.begin(), x.data.end(), std::numeric_limits<float>::quiet_NaN());
            throw std::runtime_error("planned failure");
        }
        if (call == plan->stallAt) plan->prediction.wait();
        encoder->run(x, previous);
    }
};

Handoff::Prepare fake(std::shared_ptr<Plan> plan, std::shared_ptr<LSTModel> owner = model) {
    return [plan, owner](const Step& step) -> std::unique_ptr<early::Accelerator> {
        step("load", 0);
        if (plan->blockPreparation) plan->preparation.wait();
        if (plan->failPreparation) throw std::runtime_error("planned / failure in /example/folder with spaces/file");
        return std::make_unique<Fake>(plan, owner); // Like Core ML, it does not notice a stop.
    };
}

Handoff::Native native(std::shared_ptr<LSTModel> owner = model) {
    return [owner] { return asr::nativeBlocks(segmentModel(owner.get()), 0, 24); };
}

Recognizer open(const std::shared_ptr<Handoff>& handoff, Handoff::Native make = native()) {
    auto group = handoff->open(std::move(make));
    return {group ? openGroupRecognizer(model.get(), std::move(group)) : nullptr, lst_recognizer_close};
}

void add(Output& output, const char* text) { output.push_back(text ? text : "<failed>"); }

// between(samples so far) runs before each push of 100 ms.
template <typename Between> Output speak(LSTRecognizer* recognizer, Audio audio, Between between) {
    Output output;
    for (size_t at = 0; at < audio.size(); at += 1600) {
        between(at);
        add(output, lst_recognizer_push(recognizer, audio.data() + at, std::min<size_t>(1600, audio.size() - at)));
    }
    add(output, lst_recognizer_finish(recognizer));
    return output;
}
Output speak(LSTRecognizer* recognizer, Audio audio) {
    return speak(recognizer, audio, [](size_t) {});
}
Output reference(Audio audio) {
    const Recognizer recognizer(lst_recognizer_open(model.get()), lst_recognizer_close);
    return speak(recognizer.get(), audio);
}

// A group needs 175 ms the first time and 160 ms later. finish adds six.
int groups(size_t samples) { return int((samples - 2800) / 2560) + 1 + 6; }

std::shared_ptr<Handoff> ready(const std::shared_ptr<Plan>& plan, std::chrono::milliseconds limit = 20s) {
    auto handoff = Handoff::make(limit);
    handoff->allow(true);
    // The thread of the last test can need a moment to end.
    CHECK(waitFor([&] { return handoff->prepare(fake(plan)) == Handoff::Start::started; }));
    CHECK(waitFor([&] { return handoff->snapshot().state == "ready"; }));
    return handoff;
}

bool matches(const early::Segment& s, int accelerated, int nativeGroups, int replayed, Cause cause) {
    return s.acceleratedGroups == accelerated && s.nativeGroups == nativeGroups && s.replayedGroups == replayed && s.cause == cause;
}

void offByDefault(Audio audio) {
    const auto plan = std::make_shared<Plan>();
    const auto handoff = Handoff::make(20s);
    CHECK(handoff->prepare(fake(plan)) == Handoff::Start::notAllowed);
    const auto recognizer = open(handoff);
    CHECK(speak(recognizer.get(), audio) == reference(audio));
    CHECK(matches(handoff->snapshot().recent.back(), 0, groups(audio.size()), 0, Cause::notAllowed));
    CHECK(plan->made == 0);
}

void acceleratedOnly(Audio audio, Audio other) {
    const auto plan = std::make_shared<Plan>();
    const auto handoff = ready(plan);
    CHECK(handoff->prepare(fake(plan)) == Handoff::Start::alreadyReady);
    const auto recognizer = open(handoff);
    CHECK(speak(recognizer.get(), audio) == reference(audio));
    CHECK(speak(recognizer.get(), other) == reference(other)); // Nothing of the last utterance is left.
    const auto s = handoff->snapshot();
    CHECK(matches(s.recent[0], groups(audio.size()), 0, 0, Cause::none));
    CHECK(matches(s.recent[1], groups(other.size()), 0, 0, Cause::none));
    CHECK(plan->calls == groups(audio.size()) + groups(other.size())); // No hidden work.
    CHECK(s.segments == 1);
}

// Every group, also the six of finish.
void failureAnywhere(Audio audio) {
    const auto expected = reference(audio);
    const int total = groups(audio.size());
    for (int at = 0; at < total; ++at) {
        const auto plan = std::make_shared<Plan>();
        plan->failAt = at;
        const auto handoff = ready(plan);
        const auto recognizer = open(handoff);
        CHECK(speak(recognizer.get(), audio) == expected);
        const auto s = handoff->snapshot();
        CHECK(matches(s.recent.back(), at, total - at, at, Cause::failed));
        CHECK(plan->calls == at + 1);
        CHECK(s.state == "failed" && s.error == "planned failure");
        CHECK(speak(recognizer.get(), audio) == expected); // Stays on the CPU engine.
        CHECK(plan->calls == at + 1);
    }
}

void lateInHistory(Audio longest) {
    const auto expected = reference(longest);
    for (const int workers : {0, -1, 1, 2, 4}) { // The normal way, one group at a time, and each number of threads.
        const auto plan = std::make_shared<Plan>();
        plan->failAt = 199; // The last group that 800 rows can hold.
        const auto handoff = ready(plan);
        const auto recognizer = open(handoff);
        early::replayWorkers = workers;
        CHECK(speak(recognizer.get(), longest) == expected);
        early::replayWorkers = 0;
        CHECK(matches(handoff->snapshot().recent.back(), 199, groups(longest.size()) - 199, 199, Cause::failed));
    }
}

// An engine without rebuild must still work.
struct Plain final : asr::EncoderGroup {
    std::unique_ptr<asr::EncoderGroup> encoder = asr::nativeBlocks(segmentModel(model.get()), 0, 24);
    void run(asr::Matrix& x, int previous) override { encoder->run(x, previous); }
};

void engineWithoutRebuild(Audio audio) {
    const auto plan = std::make_shared<Plan>();
    plan->failAt = 20;
    const auto handoff = ready(plan);
    const auto recognizer = open(handoff, [] { return std::make_unique<Plain>(); });
    CHECK(speak(recognizer.get(), audio) == reference(audio));
    CHECK(matches(handoff->snapshot().recent.back(), 20, groups(audio.size()) - 20, 20, Cause::failed));
}

void longerThanHistory(Audio longest, Audio audio) {
    const auto plan = std::make_shared<Plan>();
    const auto handoff = ready(plan);
    const auto recognizer = open(handoff);
    CHECK(speak(recognizer.get(), longest) == reference(longest));
    CHECK(matches(handoff->snapshot().recent.back(), 200, groups(longest.size()) - 200, 200, Cause::historyFull));
    CHECK(speak(recognizer.get(), audio) == reference(audio)); // Not a failure: used again.
    CHECK(matches(handoff->snapshot().recent.back(), groups(audio.size()), 0, 0, Cause::none));
}

void readyInTheMiddle(Audio audio) {
    const auto plan = std::make_shared<Plan>();
    plan->blockPreparation = true;
    const auto handoff = Handoff::make(20s);
    handoff->allow(true);
    CHECK(waitFor([&] { return handoff->prepare(fake(plan)) == Handoff::Start::started; }));
    CHECK(handoff->prepare(fake(plan)) == Handoff::Start::busy);
    const auto recognizer = open(handoff);
    const auto expected = reference(audio);
    CHECK(speak(recognizer.get(), audio, [&](size_t at) {
        if (at != 32000) return;
        CHECK(handoff->snapshot().recent.back().nativeGroups > 0); // Speech did not wait.
        plan->preparation.open();
        CHECK(waitFor([&] { return handoff->snapshot().state == "ready"; }));
    }) == expected);
    CHECK(matches(handoff->snapshot().recent.back(), 0, groups(audio.size()), 0, Cause::notReady));
    CHECK(speak(recognizer.get(), audio) == expected);
    CHECK(matches(handoff->snapshot().recent.back(), groups(audio.size()), 0, 0, Cause::none));
}

void backgroundAndReturn(Audio audio) {
    const auto plan = std::make_shared<Plan>();
    const auto handoff = ready(plan);
    const auto recognizer = open(handoff);
    const auto expected = reference(audio);
    int calls = 0;
    CHECK(speak(recognizer.get(), audio, [&](size_t at) {
        if (at != 32000) return;
        handoff->allow(false);
        handoff->allow(true); // At once: this utterance must not go back.
        calls = plan->calls;
    }) == expected);
    CHECK(calls > 0 && plan->calls == calls);
    CHECK(matches(handoff->snapshot().recent.back(), calls, groups(audio.size()) - calls, calls, Cause::revoked));
    CHECK(speak(recognizer.get(), audio) == expected); // The old state in the accelerator does not matter.
    CHECK(plan->calls == calls + groups(audio.size()));
    handoff->allow(false);
    CHECK(speak(recognizer.get(), audio) == expected);
    CHECK(matches(handoff->snapshot().recent.back(), 0, groups(audio.size()), 0, Cause::notAllowed));
}

// Revokes at the two moments between the permission and the call: before the job
// is queued, and while it waits. Turning it on again at once must not save it.
void revokedBeforeTheCall(Audio audio, std::function<void()>& moment) {
    const auto plan = std::make_shared<Plan>();
    const auto handoff = ready(plan);
    const auto recognizer = open(handoff);
    const auto expected = reference(audio);
    int seen = 0;
    moment = [&] {
        if (seen++ != 5) return;
        handoff->allow(false);
        handoff->allow(true);
    };
    CHECK(speak(recognizer.get(), audio) == expected);
    CHECK(plan->calls == 5);
    CHECK(matches(handoff->snapshot().recent.back(), 5, groups(audio.size()) - 5, 5, Cause::revoked));
    CHECK(speak(recognizer.get(), audio) == expected);
    CHECK(plan->calls == 5 + groups(audio.size()));
    handoff->unload();
    CHECK(waitFor([&] { return plan->alive == 0; }));
    moment = nullptr;
}

void noMemoryForAJob(Audio audio) {
    const auto plan = std::make_shared<Plan>();
    const auto handoff = ready(plan);
    const auto recognizer = open(handoff);
    int seen = 0;
    early::beforeQueue = [&] {
        if (seen++ == 5) throw std::bad_alloc();
    };
    CHECK(speak(recognizer.get(), audio) == reference(audio));
    early::beforeQueue = nullptr;
    CHECK(matches(handoff->snapshot().recent.back(), 5, groups(audio.size()) - 5, 5, Cause::noMemory));
    CHECK(handoff->snapshot().state == "ready");
}

void timeoutAndLateResult(Audio audio) {
    const auto plan = std::make_shared<Plan>();
    plan->stallAt = 5;
    // Long enough for a normal prediction, also with a sanitizer.
    const auto handoff = ready(plan, 3s);
    const auto recognizer = open(handoff);
    const auto expected = reference(audio);
    CHECK(speak(recognizer.get(), audio, [&](size_t at) {
        if (at == 48000) plan->prediction.open(); // The late result arrives in the same utterance.
    }) == expected);
    auto s = handoff->snapshot();
    CHECK(matches(s.recent.back(), 5, groups(audio.size()) - 5, 5, Cause::timedOut));
    CHECK(s.state == "failed" && s.error.find("longer than") != std::string::npos);
    CHECK(plan->calls == 6);
    CHECK(waitFor([&] { return plan->alive == 0; }));
    const auto next = std::make_shared<Plan>();
    CHECK(waitFor([&] { return handoff->prepare(fake(next)) == Handoff::Start::started; }));
    CHECK(waitFor([&] { return handoff->snapshot().state == "ready"; }));
    CHECK(speak(recognizer.get(), audio) == expected);
    CHECK(next->calls == groups(audio.size()));
}

void onlyOneStuckThread(Audio audio) {
    const auto plan = std::make_shared<Plan>();
    plan->stallAt = 0;
    const auto handoff = ready(plan, 100ms);
    const auto recognizer = open(handoff);
    CHECK(speak(recognizer.get(), audio) == reference(audio));
    const auto other = Handoff::make(20s); // Another session of the same process.
    other->allow(true);
    for (int i = 0; i < 20; ++i) {
        CHECK(handoff->prepare(fake(plan)) == Handoff::Start::busy);
        CHECK(other->prepare(fake(plan)) == Handoff::Start::busy);
    }
    CHECK(plan->made == 1 && handoff->snapshot().threadAlive);
    plan->prediction.open();
    CHECK(waitFor([&] { return !handoff->snapshot().threadAlive; }));
}

// A stop of a preparation that cannot be interrupted, in three ways.
void lateLoad(Audio audio, int kind) {
    const auto plan = std::make_shared<Plan>();
    plan->blockPreparation = true;
    auto handoff = Handoff::make(20s);
    handoff->allow(true);
    CHECK(waitFor([&] { return handoff->prepare(fake(plan)) == Handoff::Start::started; }));
    CHECK(waitFor([&] { return plan->preparation.reached.load(); }));
    const auto start = Clock::now();
    if (kind == 0) handoff->unload();
    if (kind == 1) handoff->allow(false);
    if (kind == 2) handoff.reset();
    CHECK(Clock::now() - start < 1s);
    if (handoff) {
        CHECK(handoff->snapshot().state == "stopped");
        handoff->allow(true); // The late model must not come back.
        CHECK(handoff->prepare(fake(plan)) == Handoff::Start::busy);
    }
    plan->preparation.open();
    CHECK(waitFor([&] { return plan->made == 1 && plan->alive == 0; }));
    if (!handoff) return;
    CHECK(handoff->snapshot().state == "stopped");
    const auto recognizer = open(handoff);
    CHECK(speak(recognizer.get(), audio) == reference(audio));
    CHECK(plan->calls == 0);
}

void unloadWhileSpeaking(Audio audio) {
    const auto plan = std::make_shared<Plan>();
    const auto handoff = ready(plan);
    const auto recognizer = open(handoff);
    CHECK(speak(recognizer.get(), audio, [&](size_t at) {
        if (at == 32000) handoff->unload();
        if (at == 48000) CHECK(waitFor([&] { return plan->alive == 0; })); // Released during speech.
    }) == reference(audio));
    CHECK(handoff->snapshot().recent.back().cause == Cause::revoked);
}

// Controls from another thread while speech runs. For the thread sanitizer.
void busyControls(Audio audio) {
    const auto plan = std::make_shared<Plan>();
    const auto handoff = ready(plan);
    const auto recognizer = open(handoff);
    const auto expected = reference(audio);
    std::atomic<bool> done{false};
    std::thread controls([&] {
        for (int i = 0; !done; ++i) {
            if (i % 40 == 0) handoff->allow(i % 80 != 0);
            if (i % 400 == 399) handoff->unload();
            handoff->prepare(fake(plan));
            handoff->snapshot();
            std::this_thread::sleep_for(1ms);
        }
    });
    for (int i = 0; i < 4; ++i) CHECK(speak(recognizer.get(), audio) == expected);
    done = true;
    controls.join();
    handoff->unload();
    for (const auto& s : handoff->snapshot().recent) CHECK(s.acceleratedGroups + s.nativeGroups == groups(audio.size()));
}

void closeInAnyOrder(Audio audio, bool modelFirst) {
    const auto plan = std::make_shared<Plan>();
    plan->stallAt = 3;
    // An alias with its own count shows when the last user has gone.
    std::shared_ptr<LSTModel> owner(model.get(), [plan, keep = model](LSTModel*) { plan->modelGone = true; });
    auto handoff = Handoff::make(3s); // Only the planned stall may take this long.
    handoff->allow(true);
    CHECK(waitFor([&] { return handoff->prepare(fake(plan, owner)) == Handoff::Start::started; }));
    CHECK(waitFor([&] { return handoff->snapshot().state == "ready"; }));
    auto recognizer = open(handoff, native(owner));
    owner.reset();
    handoff->allow(false); // The same steps as lstx_close.
    handoff->allow(true);
    if (modelFirst) {
        handoff->unload();
        handoff.reset();
        CHECK(speak(recognizer.get(), audio) == reference(audio)); // It goes on alone.
        recognizer.reset();
    } else {
        CHECK(speak(recognizer.get(), audio) == reference(audio)); // Leaves a stuck prediction.
        recognizer.reset();
        handoff->unload();
        handoff.reset();
        CHECK(plan->alive == 1 && !plan->modelGone);
        plan->prediction.open();
    }
    CHECK(waitFor([&] { return plan->alive == 0 && plan->modelGone; }));
    CHECK(!plan->releasedAfterModel);
}

void failedPreparation(Audio audio) {
    const auto plan = std::make_shared<Plan>();
    plan->failPreparation = true;
    const auto handoff = Handoff::make(20s);
    handoff->allow(true);
    CHECK(waitFor([&] { return handoff->prepare(fake(plan)) == Handoff::Start::started; }));
    CHECK(waitFor([&] { return handoff->snapshot().state == "failed"; }));
    CHECK(handoff->snapshot().error == "planned / failure in ...");
    const auto recognizer = open(handoff);
    CHECK(speak(recognizer.get(), audio) == reference(audio));
    CHECK(plan->made == 0); // Nothing retries.
}

// The CPU engine itself fails during the replay.
struct BrokenOnce final : asr::EncoderGroup {
    std::unique_ptr<asr::EncoderGroup> encoder = asr::nativeBlocks(segmentModel(model.get()), 0, 24);
    std::shared_ptr<int> left;
    explicit BrokenOnce(std::shared_ptr<int> l) : left(std::move(l)) {}
    void run(asr::Matrix& x, int previous) override {
        if ((*left)-- == 0) throw std::runtime_error("planned CPU failure");
        encoder->run(x, previous);
    }
};

void nativeFailure(Audio audio, bool inRebuild) {
    const auto plan = std::make_shared<Plan>();
    plan->failAt = 10;
    const auto handoff = ready(plan);
    const auto left = std::make_shared<int>(4);
    const auto recognizer = inRebuild ? open(handoff) : open(handoff, [left] { return std::make_unique<BrokenOnce>(left); });
    if (inRebuild) asr::rebuildFaultForTest = 25; // Block 2 of 24, on one of the threads.
    bool failed = false;
    for (size_t at = 0; !failed && at < audio.size(); at += 1600)
        failed = !lst_recognizer_push(recognizer.get(), audio.data() + at, std::min<size_t>(1600, audio.size() - at));
    CHECK(failed); // Reported, never hidden.
    CHECK(handoff->snapshot().recent.back().nativeFailed);
    CHECK(speak(recognizer.get(), audio) == reference(audio)); // The next utterance is clean.
    CHECK(!handoff->snapshot().recent.back().nativeFailed);
}

void oneRecognizer() {
    const auto handoff = Handoff::make(20s);
    auto first = open(handoff);
    CHECK(first && !open(handoff));
    first.reset();
    CHECK(bool(open(handoff)));
}

void boundedDiagnostics(Audio audio) {
    const auto handoff = Handoff::make(20s);
    const auto recognizer = open(handoff);
    for (int i = 0; i < 40; ++i) speak(recognizer.get(), audio.first(4000));
    const auto s = handoff->snapshot();
    CHECK(s.recent.size() == 32 && s.recent.back().id == 40 && s.segments == 39);
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 3 && argc != 4) {
        std::fprintf(stderr, "usage: %s <data folder> <pcm> [part of a test name]\n", argv[0]);
        return 2;
    }
    model.reset(lst_model_open(argv[1], nullptr, nullptr), lst_model_close);
    std::ifstream file(argv[2], std::ios::binary);
    const std::string bytes((std::istreambuf_iterator<char>(file)), {});
    if (!model || bytes.size() < 40 * 32000) {
        std::fprintf(stderr, "cannot open the data, or the audio is shorter than 40 s\n");
        return 2;
    }
    std::vector<int16_t> samples(bytes.size() / 2);
    std::memcpy(samples.data(), bytes.data(), samples.size() * 2);
    const Audio all(samples), shortOne = all.first(80000), other = all.subspan(160000, 72000), longest = all.first(36 * 16000);

    int ran = 0;
    const auto test = [&](const char* name, auto body) {
        if (argc == 4 && !std::strstr(name, argv[3])) return;
        ++ran;
        current = name;
        const int before = failures;
        const auto start = Clock::now();
        body();
        std::printf("%s %s, %.1f s\n", failures == before ? "ok    " : "FAILED", name, std::chrono::duration<double>(Clock::now() - start).count());
        std::fflush(stdout);
    };
    test("off by default", [&] { offByDefault(shortOne); });
    test("accelerated only", [&] { acceleratedOnly(shortOne, other); });
    test("failure at every group", [&] { failureAnywhere(shortOne); });
    test("failure at the end of the history", [&] { lateInHistory(longest); });
    test("longer than the history", [&] { longerThanHistory(longest, shortOne); });
    test("ready in the middle", [&] { readyInTheMiddle(shortOne); });
    test("background and return", [&] { backgroundAndReturn(shortOne); });
    test("revoked before it is queued", [&] { revokedBeforeTheCall(shortOne, early::beforeQueue); });
    test("revoked before it is claimed", [&] { revokedBeforeTheCall(shortOne, early::beforeClaim); });
    test("no memory for a job", [&] { noMemoryForAJob(shortOne); });
    test("timeout and late result", [&] { timeoutAndLateResult(shortOne); });
    test("only one stuck thread", [&] { onlyOneStuckThread(shortOne); });
    test("unload during the load", [&] { lateLoad(shortOne, 0); });
    test("background during the load", [&] { lateLoad(shortOne, 1); });
    test("close during the load", [&] { lateLoad(shortOne, 2); });
    test("unload while speaking", [&] { unloadWhileSpeaking(shortOne); });
    test("busy controls", [&] { busyControls(shortOne); });
    test("close the session first", [&] { closeInAnyOrder(shortOne, true); });
    test("close the recognizer first", [&] { closeInAnyOrder(shortOne, false); });
    test("failed preparation", [&] { failedPreparation(shortOne); });
    test("engine without rebuild", [&] { engineWithoutRebuild(shortOne); });
    test("failure of the CPU engine", [&] { nativeFailure(shortOne, false); });
    test("failure of the rebuild", [&] { nativeFailure(shortOne, true); });
    test("one recognizer", [&] { oneRecognizer(); });
    test("bounded diagnostics", [&] { boundedDiagnostics(shortOne); });
    if (!ran) std::printf("no test has this name\n");
    std::printf("%s\n", failures || !ran ? "FAILED" : "PASSED");
    return failures || !ran ? 1 : 0;
}
