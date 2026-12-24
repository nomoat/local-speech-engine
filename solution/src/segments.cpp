#include "engine.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <string_view>

namespace asr {
namespace {

constexpr int kStep = kRate / 100;
constexpr int kMaxFrames = 1850; // Keep decoder history within a single utterance.

// RMS after subtracting a 10 ms frame's mean. Ignore DC offsets when looking
// for silence. Use the actual length of the last (possibly partial) frame.
std::vector<float> levels(Samples samples) {
    std::vector<float> rms;
    while (!samples.empty()) {
        auto frame = samples.first(std::min<size_t>(kStep, samples.size()));
        double sum = 0, square = 0;
        for (int x : frame) {
            sum += x;
            square += double(x) * x;
        }
        double mean = sum / frame.size();
        rms.push_back(std::sqrt(std::max(0., square / frame.size() - mean * mean)));
        samples = samples.subspan(frame.size());
    }
    return rms;
}

// When speech continues for more than 18.5 seconds, prefer the center of
// a pause over a fixed cut. Compare 100 ms windows in the last six seconds.
int quietCut(const std::vector<float>& rms, int begin, int end) {
    // Leave at least two seconds of context for the last segment.
    int best = std::min(end - 200, begin + kMaxFrames);
    float minimum = std::numeric_limits<float>::max();
    for (int t = best; t >= begin + kMaxFrames - 600; --t) {
        float cost = 0;
        for (int i = -5; i < 5; ++i) cost += rms[t + i];
        if (cost < minimum) {
            minimum = cost;
            best = t;
        }
    }
    return best;
}

void append(std::string& result, std::string_view text) {
    if (text.empty()) return;
    if (!result.empty()) {
        bool separated = false;
        for (auto mark : {"\u3002", "\uff0c", "\uff1f", "\uff01", "\u3001", "…", ".", ",", "?", "!"})
            separated |= result.ends_with(mark) || text.starts_with(mark);
        if (!separated) result += "\u3002";
    }
    result += text;
}

} // namespace

std::string transcribe(const Model& model, Samples samples) {
    // The frontend uses PCM units, so raise the level for recordings with
    // very low gain. Leave ordinary recordings untouched.
    int peak = 0;
    for (int s : samples) peak = std::max(peak, std::abs(s));
    std::vector<int16_t> boosted;
    if (peak > 0 && peak < 1000) {
        int gain = 6000 / peak;
        boosted.reserve(samples.size());
        for (int s : samples) boosted.push_back(s * gain);
        samples = boosted;
    }

    auto rms = levels(samples);
    int length = int(rms.size());
    float loudest = *std::max_element(rms.begin(), rms.end());
    auto sorted = rms;
    std::sort(sorted.begin(), sorted.end());
    float floor = sorted[length / 10];
    float threshold = std::max(loudest * .003f, std::min(2 * floor, loudest * .035f));
    std::string result;
    auto recognize = [&](int begin, int end) {
        while (begin < end) {
            int stop = end - begin > kMaxFrames ? quietCut(rms, begin, end) : end;
            size_t last = std::min(samples.size(), size_t(stop * kStep));
            auto piece = samples.subspan(begin * kStep, last - begin * kStep);
            append(result, decode(model, encode(model, features(model.parameters, piece))));
            begin = stop;
        }
    };

    // Keep some quiet context on both sides of speech. A pause of two
    // seconds or more resets the encoder and decoder, never the transcript.
    int first = -1, last = -1;
    for (int t = 0; t < length; ++t) {
        if (rms[t] <= threshold) continue;
        if (last >= 0 && t - last > 200) {
            recognize(first, last + 31);
            first = -1;
        }
        if (first < 0) first = std::max(0, t - 30);
        last = t;
    }
    if (first >= 0)
        recognize(first, std::min(length, last + 31));
    else
        recognize(0, std::min(length, 80)); // Constant recording, one representative window.
    return result;
}

} // namespace asr
