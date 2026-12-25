#pragma once
#include "Step.h"
#include "streaming.h"

#include <chrono>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

// Lets speech start on the CPU engine at once, while another encoder is prepared
// on its own thread. A new utterance takes that encoder only if it is ready. If it
// then fails, the CPU engine rebuilds its history from the kept inputs and goes
// on. The decoder and the text do not notice. No Core ML here.
namespace early {

// Threads that rebuild the CPU history after a failure, with the caller.
constexpr int kReplayWorkers = 4;

// Runs all 24 blocks and the last normalization for groups of four rows. Used on
// one thread only, the one that made it. run may throw at any point, and may
// change x before it does.
struct Accelerator {
    virtual ~Accelerator() = default;
    virtual void run(asr::Matrix& x, int previous) = 0;
    virtual int rows() const = 0; // Longest history.
};

// Thrown by Step after a stop.
struct Stopped : std::runtime_error {
    Stopped() : std::runtime_error("stopped") {}
};

// Why the CPU engine produced text.
enum class Cause { none, notAllowed, notReady, noMemory, revoked, failed, timedOut, historyFull };
const char* name(Cause cause);

// One utterance. Each group of 160 ms counts once, for the engine whose output
// the decoder used. Replayed groups are extra work for text that already exists.
struct Segment {
    uint64_t id = 0;
    int acceleratedGroups = 0, nativeGroups = 0;
    int replayedGroups = 0; // Set when all of them are done, because none is complete before.
    double replayMs = 0;    // The pause that the recovery added.
    Cause cause = Cause::none;
    bool nativeFailed = false;
};

struct Snapshot {
    struct Stage {
        std::string name;
        double ms = 0;
    };
    bool allowed = false;
    std::string state = "off"; // "preparing", "ready", "failed" or "stopped".
    bool threadAlive = false;  // A blocked call can keep it alive after a stop.
    std::vector<Stage> stages;
    std::string error;
    uint64_t predictions = 0;
    double predictMs = 0, longestPredictMs = 0;
    // Utterances before the newest one, also those no longer in recent. The encoder
    // does not see the end of an utterance. So the last one counts only when the
    // next one starts or the recognizer is closed.
    uint64_t segments = 0;
    std::vector<Segment> recent; // The last ones, oldest first. The newest can still be open.
};

// All functions can be called from any thread and never wait for a preparation,
// a prediction or the release of a model.
class Handoff : public std::enable_shared_from_this<Handoff> {
public:
    using Prepare = std::function<std::unique_ptr<Accelerator>(const Step&)>;
    using Native = std::function<std::unique_ptr<asr::EncoderGroup>()>;
    enum class Start { started, notAllowed, alreadyReady, busy };

    // limit is the longest wait for one prediction.
    static std::shared_ptr<Handoff> make(std::chrono::milliseconds limit);
    ~Handoff();

    // Off at first. Turning it off stops a preparation and moves the current
    // utterance to the CPU engine at its next group. When this returns, only a
    // prediction that already runs can still finish. Turning it on again affects
    // only new utterances.
    void allow(bool allowed);
    // Runs prepare on a new thread. The process has at most one such thread, so
    // this is busy until an earlier one has really ended. Nothing retries.
    Start prepare(Prepare prepare);
    // Stops a preparation, or gives up the model. For memory pressure.
    void unload();
    Snapshot snapshot() const;

    // The encoder for one recognizer, or null while an earlier one exists. It
    // keeps this object alive. native makes the CPU engine and must own what that
    // needs.
    std::shared_ptr<asr::EncoderGroup> open(Native native);

private:
    class Worker;
    class Switch;
    struct Ticket {
        std::shared_ptr<Worker> worker; // Null if the CPU engine takes the utterance.
        uint64_t epoch = 0; // Of the worker. A revocation makes it invalid.
        Cause cause = Cause::none;
    };

    explicit Handoff(std::chrono::milliseconds l) : limit(l) {}
    Ticket admit() const;
    void begin(Cause cause);
    template <typename Change> void update(Change change);
    void release();

    const std::chrono::milliseconds limit;
    // Guards everything below, for short moments only. Taken before a worker's lock.
    mutable std::mutex mutex;
    bool allowed = false, claimed = false, open_ = false;
    uint64_t segments = 0;
    std::shared_ptr<Worker> worker; // The last one, also after it ended.
    std::deque<Segment> recent;
};

#ifdef EARLY_VOICE_TEST
// Called without a lock: before a prediction is queued, on the recognizer's
// thread, and before the worker claims it. Set only while no recognizer runs.
extern std::function<void()> beforeQueue, beforeClaim;
// 0 is the normal way. A negative value replays one group at a time.
extern int replayWorkers;
#endif

} // namespace early
