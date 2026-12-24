#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace vad {

// Exact size of vad/weights/model.safetensors. The offsets in vad.cpp are only
// valid for the file with the SHA-256 recorded in the data manifest.
constexpr size_t kWeightBytes = 1144924;
constexpr int kWindow = 320, kHop = 160;

// The C++ form of vad/infer.py: calibrated 84-band frontend and VAD v4 network.
// One instance holds the state of one recording and is used on one queue.
class Detector {
    struct Impl;
    std::unique_ptr<Impl> impl;

public:
    explicit Detector(std::shared_ptr<const uint8_t> weights);
    ~Detector();
    // Appends one speech probability for every complete 10 ms hop.
    void push(std::span<const int16_t> samples, std::vector<float>& scores);
    // Scores that push() would append for this many more samples.
    size_t pending(size_t samples) const;
    void reset();
};

} // namespace vad
