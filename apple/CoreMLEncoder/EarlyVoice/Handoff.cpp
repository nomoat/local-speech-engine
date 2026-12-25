#include "Handoff.h"
#include "worker_tuning.h"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <pthread/qos.h>
#include <thread>
#include <utility>

namespace early {

namespace {

using Clock = std::chrono::steady_clock;
constexpr int kRows = 4;
constexpr size_t kMaxRecent = 32, kMaxStages = 12, kMaxError = 300;

// One worker thread for the whole process. A call that never returns then costs
// one thread and one model, not one for each attempt.
std::atomic<bool> occupied{false};

// Reasons come from the system, which can name files. Drops everything from the
// first path on. " / " only separates two reasons.
std::string withoutPaths(const std::string& reason) {
    size_t at = 0;
    while ((at = reason.find('/', at)) != std::string::npos && at + 1 < reason.size() && reason[at + 1] == ' ') ++at;
    return at == std::string::npos ? reason : reason.substr(0, at) + "...";
}

double since(Clock::time_point start) { return std::chrono::duration<double, std::milli>(Clock::now() - start).count(); }

struct CatchUp {
    const bool previous = std::exchange(asr::catchingUp, true);
    ~CatchUp() { asr::catchingUp = previous; }
};

} // namespace

#ifdef EARLY_VOICE_TEST
std::function<void()> beforeQueue, beforeClaim;
int replayWorkers = 0;
#endif

const char* name(Cause cause) {
    switch (cause) {
    case Cause::none: return "none";
    case Cause::notAllowed: return "not allowed";
    case Cause::notReady: return "not ready";
    case Cause::noMemory: return "no memory";
    case Cause::revoked: return "revoked";
    case Cause::failed: return "prediction failed";
    case Cause::timedOut: return "prediction timed out";
    case Cause::historyFull: return "history full";
    }
    return "unknown";
}

// One thread that prepares an accelerator, runs its predictions and releases it.
// The accelerator never leaves that thread, so this object is cheap to drop.
class Handoff::Worker {
    struct Job {
        asr::Matrix x;
        int previous;
        std::string error;
        bool ok = false;
    };
    enum class State { preparing, ready, failed, stopped };

    mutable std::mutex mutex;
    std::condition_variable changed;
    State state = State::preparing;
    bool stopping = false, alive = true;
    uint64_t epoch = 0;   // Changes with every revocation. An older ticket cannot queue.
    bool running = false; // The thread has claimed a job and calls the accelerator.
    int longest = 0;
    std::unique_ptr<Job> waiting, finished;
    std::vector<Snapshot::Stage> stages;
    Clock::time_point stageStart = Clock::now();
    std::string error;
    uint64_t predictions = 0;
    double predictMs = 0, longestPredictMs = 0;

    void endStage() {
        if (!stages.empty() && stages.back().ms == 0) stages.back().ms = since(stageStart);
    }

    void enter(const char* stage) {
        const std::lock_guard lock(mutex);
        if (stopping) throw Stopped();
        if (!stages.empty() && stages.back().name == stage) return;
        endStage();
        stageStart = Clock::now();
        if (stages.size() < kMaxStages) stages.push_back({stage, 0});
    }

    void fail(const std::string& reason) { // With the lock.
        if (state == State::preparing || state == State::ready) { // Keep the first reason.
            state = State::failed;
            error = withoutPaths(reason).substr(0, kMaxError);
        }
        stopping = true;
    }

    std::unique_ptr<Accelerator> make(const Prepare& prepare) {
        std::string reason = "unknown error";
        try {
            auto engine = prepare([this](const char* stage, double) { enter(stage); });
            const std::lock_guard lock(mutex);
            endStage();
            if (engine && !stopping) {
                longest = engine->rows();
                state = State::ready;
            } else {
                fail("nothing was prepared");
            }
            return engine; // Also after a stop: work releases it.
        } catch (const std::exception& failure) {
            reason = failure.what();
        } catch (...) {
        }
        const std::lock_guard lock(mutex);
        endStage();
        fail(reason);
        return nullptr;
    }

    void serve(Accelerator& engine) {
        std::unique_lock lock(mutex);
        while (true) {
            changed.wait(lock, [&] { return stopping || waiting; });
#ifdef EARLY_VOICE_TEST
            if (beforeClaim && !stopping) {
                lock.unlock();
                beforeClaim();
                lock.lock();
            }
#endif
            if (stopping) return;
            if (!waiting) continue; // Revoked.
            // From here on this one call can still finish after a revocation.
            auto job = std::move(waiting);
            running = true;
            lock.unlock();
            const auto start = Clock::now();
            try {
                engine.run(job->x, job->previous);
                job->ok = true;
            } catch (const std::exception& failure) {
                job->error = failure.what();
            } catch (...) {
                job->error = "unknown error";
            }
            const double elapsed = since(start);
            lock.lock();
            running = false;
            ++predictions;
            predictMs += elapsed;
            longestPredictMs = std::max(longestPredictMs, elapsed);
            // After a timeout nobody waits, and the next pass ends the thread.
            if (!job->ok) fail(job->error);
            finished = std::move(job);
            changed.notify_all();
        }
    }

    void work(Prepare prepare) {
        // The CPU engine is recognizing speech at the same time.
        pthread_set_qos_class_self_np(QOS_CLASS_UTILITY, 0);
        if (auto engine = make(prepare)) {
            pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
            serve(*engine);
        }
    }

public:
    // Null if the process still has a worker thread.
    static std::shared_ptr<Worker> start(Prepare prepare) {
        if (occupied.exchange(true)) return nullptr;
        try {
            auto worker = std::make_shared<Worker>();
            std::thread([worker, prepare = std::move(prepare)]() mutable {
                worker->work(std::move(prepare));
                prepare = nullptr;
                {
                    const std::lock_guard lock(worker->mutex);
                    worker->alive = false;
                }
                worker.reset();
                occupied = false; // Last: everything is released now.
            }).detach();
            return worker;
        } catch (...) {
            occupied = false;
            throw;
        }
    }

    enum class Outcome { done, stopped, failed, timedOut };

    // x stays as it is. result is set only for done. Throws bad_alloc before
    // anything has changed.
    Outcome predict(uint64_t ticket, const asr::Matrix& x, int previous, std::chrono::milliseconds limit, asr::Matrix& result) {
#ifdef EARLY_VOICE_TEST
        if (beforeQueue) beforeQueue();
#endif
        auto job = std::make_unique<Job>(Job{x, previous, {}, false});
        std::unique_lock lock(mutex);
        if (stopping || state != State::ready || epoch != ticket) return Outcome::stopped;
        finished.reset();
        waiting = std::move(job);
        changed.notify_all();
        // A revocation removes a job that is not claimed yet, which ends the wait.
        if (!changed.wait_for(lock, limit, [&] { return finished || (!waiting && !running); })) {
            waiting.reset();
            fail("a prediction took longer than " + std::to_string(limit.count()) + " ms");
            changed.notify_all();
            return Outcome::timedOut;
        }
        if (!finished) return Outcome::stopped;
        const auto done = std::move(finished);
        if (!done->ok) return Outcome::failed;
        result = std::move(done->x);
        return Outcome::done;
    }

    // When this returns, no job of an earlier ticket can start any more. A ready
    // accelerator stays for new tickets, but a preparation ends.
    void revoke() {
        const std::lock_guard lock(mutex);
        ++epoch;
        waiting.reset();
        if (state == State::preparing) {
            state = State::stopped;
            stopping = true;
        }
        changed.notify_all();
    }

    void stop() {
        const std::lock_guard lock(mutex);
        ++epoch;
        waiting.reset();
        if (state == State::preparing || state == State::ready) state = State::stopped;
        stopping = true;
        changed.notify_all();
    }

    bool ready() const {
        const std::lock_guard lock(mutex);
        return state == State::ready;
    }
    // False if a new utterance cannot use it.
    bool ticket(uint64_t& value) const {
        const std::lock_guard lock(mutex);
        value = epoch;
        return state == State::ready;
    }
    int rows() const {
        const std::lock_guard lock(mutex);
        return longest;
    }
    void describe(Snapshot& s) const {
        const std::lock_guard lock(mutex);
        s.state = state == State::preparing ? "preparing" : state == State::ready ? "ready" : state == State::failed ? "failed" : "stopped";
        s.threadAlive = alive;
        s.stages = stages;
        if (!s.stages.empty() && s.stages.back().ms == 0) s.stages.back().ms = since(stageStart); // Still running.
        s.error = error;
        s.predictions = predictions;
        s.predictMs = predictMs;
        s.longestPredictMs = longestPredictMs;
    }
};

// The encoder that a recognizer sees. Used on that recognizer's thread only.
class Handoff::Switch final : public asr::EncoderGroup {
    const std::shared_ptr<Handoff> handoff;
    const Native makeNative; // Owns what native refers to, so it is released later.
    std::unique_ptr<asr::EncoderGroup> native;
    Ticket ticket;
    std::vector<float> inputs; // What the accelerator got in this utterance.
    int held = -1;             // Rows so far, or -1 after a failure.

    void begin() {
        ticket = handoff->admit();
        if (ticket.worker) {
            try {
                inputs.resize(size_t(ticket.worker->rows()) * asr::kAcoustic);
                native.reset(); // Its history can take more than 100 MiB.
            } catch (const std::bad_alloc&) {
                ticket = {nullptr, 0, Cause::noMemory};
            }
        }
        handoff->begin(ticket.cause);
        held = 0;
    }

    // Returns none if x is now the output. Otherwise x is unchanged.
    Cause accelerate(asr::Matrix& x, int previous) {
        if (previous + kRows > ticket.worker->rows()) return Cause::historyFull;
        asr::Matrix result(0, 0);
        try {
            switch (ticket.worker->predict(ticket.epoch, x, previous, handoff->limit, result)) {
            case Worker::Outcome::done: break;
            case Worker::Outcome::stopped: return Cause::revoked;
            case Worker::Outcome::failed: return Cause::failed;
            case Worker::Outcome::timedOut: return Cause::timedOut;
            }
        } catch (const std::bad_alloc&) {
            return Cause::noMemory;
        }
        std::copy(x.data.begin(), x.data.end(), inputs.begin() + ptrdiff_t(previous) * asr::kAcoustic);
        x = std::move(result);
        handoff->update([](Segment& s) { ++s.acceleratedGroups; });
        return Cause::none;
    }

    asr::EncoderGroup& cpu() {
        if (!native) native = makeNative();
        if (!native) throw std::runtime_error("cannot open the CPU encoder");
        return *native;
    }

    // Gives the CPU engine the history before this group. The outputs are not
    // needed: the decoder already used those of the accelerator. The inputs are
    // not needed afterwards.
    void replay(int previous) {
        const auto start = Clock::now();
        int workers = kReplayWorkers;
#ifdef EARLY_VOICE_TEST
        if (replayWorkers) workers = replayWorkers;
#endif
        try {
            if (workers < 0 || !cpu().rebuild(inputs.data(), previous, workers)) replayOneByOne(previous);
        } catch (...) {
            handoff->update([&](Segment& s) { s.replayMs = since(start); });
            throw;
        }
        handoff->update([&](Segment& s) {
            s.replayedGroups = previous / kRows;
            s.replayMs = since(start);
        });
    }

    // The plain way, for engines without rebuild, and the reference in tests.
    void replayOneByOne(int previous) {
        const CatchUp mode;
        for (int at = 0; at < previous; at += kRows) {
            asr::Matrix x(kRows, asr::kAcoustic);
            std::copy_n(inputs.begin() + ptrdiff_t(at) * asr::kAcoustic, x.data.size(), x.data.begin());
            cpu().run(x, at);
        }
    }

public:
    Switch(std::shared_ptr<Handoff> h, Native n) : handoff(std::move(h)), makeNative(std::move(n)) {}
    ~Switch() override {
        native.reset();
        handoff->release();
    }

    void run(asr::Matrix& x, int previous) override {
        if (x.rows != kRows || x.cols != asr::kAcoustic) throw std::runtime_error("the encoder needs one 160 ms group");
        if (previous == 0) begin();
        else if (previous != held) throw std::runtime_error("the encoder does not have the complete history");
        held = -1;
        Cause cause = Cause::none;
        if (ticket.worker) {
            cause = accelerate(x, previous);
            if (cause == Cause::none) {
                held = previous + kRows;
                return;
            }
            // For the rest of this utterance, whatever happens to the permission.
            ticket.worker.reset();
            handoff->update([&](Segment& s) { s.cause = cause; });
        }
        try {
            if (cause != Cause::none) replay(previous);
            cpu().run(x, previous);
        } catch (...) {
            // The recognizer reports the failure and starts again with an empty history.
            native.reset();
            handoff->update([](Segment& s) { s.nativeFailed = true; });
            throw;
        }
        handoff->update([](Segment& s) { ++s.nativeGroups; });
        held = previous + kRows;
    }
};

std::shared_ptr<Handoff> Handoff::make(std::chrono::milliseconds limit) { return std::shared_ptr<Handoff>(new Handoff(limit)); }

Handoff::~Handoff() {
    if (worker) worker->stop();
}

void Handoff::allow(bool value) {
    const std::lock_guard lock(mutex);
    allowed = value;
    if (!value && worker) worker->revoke();
}

Handoff::Start Handoff::prepare(Prepare prepare) {
    const std::lock_guard lock(mutex);
    if (!allowed) return Start::notAllowed;
    if (worker && worker->ready()) return Start::alreadyReady;
    auto next = Worker::start(std::move(prepare));
    if (!next) return Start::busy;
    worker = std::move(next);
    return Start::started;
}

void Handoff::unload() {
    const std::lock_guard lock(mutex);
    if (worker) worker->stop();
}

Handoff::Ticket Handoff::admit() const {
    const std::lock_guard lock(mutex);
    if (!allowed) return {nullptr, 0, Cause::notAllowed};
    uint64_t epoch = 0;
    if (!worker || !worker->ticket(epoch)) return {nullptr, 0, Cause::notReady};
    return {worker, epoch, Cause::none};
}

void Handoff::begin(Cause cause) {
    const std::lock_guard lock(mutex);
    if (open_) ++segments;
    open_ = true;
    Segment next;
    next.id = segments + 1;
    next.cause = cause;
    recent.push_back(next);
    if (recent.size() > kMaxRecent) recent.pop_front();
}

template <typename Change> void Handoff::update(Change change) {
    const std::lock_guard lock(mutex);
    change(recent.back());
}

void Handoff::release() {
    const std::lock_guard lock(mutex);
    if (open_) ++segments;
    open_ = false;
    claimed = false;
}

std::shared_ptr<asr::EncoderGroup> Handoff::open(Native native) {
    {
        const std::lock_guard lock(mutex);
        if (claimed) return nullptr;
        claimed = true;
    }
    try {
        return std::make_shared<Switch>(shared_from_this(), std::move(native));
    } catch (...) {
        release();
        throw;
    }
}

Snapshot Handoff::snapshot() const {
    Snapshot result;
    const std::lock_guard lock(mutex);
    result.allowed = allowed;
    if (worker) worker->describe(result);
    result.segments = segments;
    result.recent.assign(recent.begin(), recent.end());
    return result;
}

} // namespace early
