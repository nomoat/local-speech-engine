#pragma once

#include "engine.h"
#if defined(ASR_EARLY_VOICE_EXPERIMENT) && defined(EARLY_VOICE_TEST)
#include <atomic>
#endif

namespace asr {

#ifdef ASR_SEGMENT_EXPERIMENT
// Runs the encoder between attention steps somewhere else. Products do not
// define this macro, so their build has no trace of it. Each 160 ms group calls
// begin, run for every segment in order, and end. Segment k finishes block k - 1
// from its attention result (4 x 1024) and starts block k up to its query, key
// and value rows (4 x 3072). The first segment has no attention input and the
// last one has no output. Report a failure by throwing. Never substitute
// results, because the caller must know which engine produced the text.
struct EncoderSegments {
    static constexpr int kCount = 25;
    virtual ~EncoderSegments() = default;
    virtual void begin(const Matrix& x) = 0; // 4 x 880
    virtual void run(int segment, const Matrix* attention, Matrix* qkv) = 0;
    virtual void end(Matrix& x) = 0; // After the last normalization.
};

// The same segments on the CPU engine, as a reference.
std::unique_ptr<EncoderSegments> nativeSegments(const Model& model);
#endif

#ifdef ASR_STATE_EXPERIMENT
// Runs whole encoder blocks, with their attention history, somewhere else. A
// separate macro keeps it out of products and out of the segment experiment.
// x has the four rows of one group and is replaced. previous is the number of
// earlier rows in this utterance: zero starts a new one, and nothing from the
// last one may be visible. Report a failure by throwing.
struct EncoderGroup {
    virtual ~EncoderGroup() = default;
    virtual void run(Matrix& x, int previous) = 0;
#ifdef ASR_EARLY_VOICE_EXPERIMENT
    // Leaves exactly the history that run leaves for all these rows, from an empty
    // start, but gives no output. inputs has rows x 880 values and is overwritten.
    // Uses at most workers threads. Returns false, and changes nothing, if this
    // group cannot do it. After an exception the history is not usable.
    virtual bool rebuild([[maybe_unused]] float* inputs, [[maybe_unused]] int rows, [[maybe_unused]] int workers) { return false; }
#ifdef EARLY_VOICE_TEST
    // [head][key or value][row][128], with kRows rows for each part.
    virtual const float* historyForTest([[maybe_unused]] int block) const { return nullptr; }
#endif
#endif
};
#if defined(ASR_EARLY_VOICE_EXPERIMENT) && defined(EARLY_VOICE_TEST)
// Counts down with every group that rebuild starts in a layer, and throws at one.
inline std::atomic<int> rebuildFaultForTest{0};
#endif

// Blocks first to last - 1 on the CPU engine, with their own history. The last
// normalization belongs to block 23.
std::unique_ptr<EncoderGroup> nativeBlocks(const Model& model, int first, int last);
#endif

// The acoustic transformer sees the current four rows and all earlier
// groups. Each group covers 16 feature frames, or 160 ms of new audio.
struct AcousticState {
    // 48 seconds of audio and the six padded groups at the end, rounded up.
    static constexpr int kRows = 1280;
    int rows = 0;
    // Each head has its own contiguous keys and values, in the order
    // [head][key or value][row][128]. Pages are only used once written.
    std::array<std::unique_ptr<float[]>, 24> history;
    std::array<float, 4 * kBands> left{};
#ifdef ASR_SEGMENT_EXPERIMENT
    EncoderSegments* segments = nullptr;
#endif
#ifdef ASR_STATE_EXPERIMENT
    EncoderGroup* group = nullptr;
#endif
    void reset() {
        rows = 0;
    }
};

Matrix featureFrames(const Parameters& parameters, Samples samples, int frames);
Matrix encodeNext(const Model& model, AcousticState& state, const Matrix& frames);

// Both calls return the cumulative token bytes for the current utterance.
// The caller handles incomplete UTF-8 at the end of a partial response.
class Stream {
    struct Impl;
    std::unique_ptr<Impl> impl;

public:
    explicit Stream(const Model& model);
#ifdef ASR_SEGMENT_EXPERIMENT
    // Call between utterances. The segments must outlive the stream.
    void use(EncoderSegments* segments);
#endif
#ifdef ASR_STATE_EXPERIMENT
    void use(EncoderGroup* group); // The same rules.
#endif
    ~Stream();
    const std::string& push(Samples samples);
    std::string finish();
    void reset();
    // True when one more 160 ms group could leave too few slots for finish().
    bool needsBoundary() const;
};

} // namespace asr
