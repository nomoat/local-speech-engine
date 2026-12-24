#pragma once

#include "engine.h"

namespace asr {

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
    ~Stream();
    const std::string& push(Samples samples);
    std::string finish();
    void reset();
    // True when one more 160 ms group could leave too few slots for finish().
    bool needsBoundary() const;
};

} // namespace asr
