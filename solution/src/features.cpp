#include "streaming.h"

#include <Accelerate/Accelerate.h>
#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>
#include <stdexcept>

namespace asr {
namespace {

constexpr int kWindow = 400; // 25 ms
constexpr int kHop = 160;    // 10 ms
constexpr int kFFT = 512;
constexpr int kBins = kFFT / 2 + 1;

struct FilterBank {
    FFTSetup fft;
    float window[kWindow];
    float weights[kBands][kBins];

    FilterBank() : fft(vDSP_create_fftsetup(9, kFFTRadix2)) {
        if (!fft) throw std::runtime_error("cannot initialize FFT");
        for (int i = 0; i < kWindow; ++i) {
            double phase = 2 * std::numbers::pi * i / (kWindow - 1);
            window[i] = std::pow(.5 - .5 * std::cos(phase), .85);
        }
        auto mel = [](double hz) { return std::log1p(hz / 700.); };
        const double start = mel(20), step = (mel(kRate / 2) - start) / (kBands + 1);
        for (int k = 0; k < kBins; ++k) {
            double center = (mel(double(k) * kRate / kFFT) - start) / step;
            for (int b = 0; b < kBands; ++b)
                weights[b][k] = std::max(0., 1 - std::abs(center - (b + 1)));
        }
    }
    ~FilterBank() { vDSP_destroy_fftsetup(fft); }

    void frame(const Parameters& parameters, Samples input, float* out) const {
        // Keep the original PCM amplitude. Each frame has its own DC removal
        // and pre-emphasis, including when it overlaps the previous frame.
        alignas(64) float real[kFFT]{}, imag[kFFT]{}, power[kBins];
        int sum = 0;
        for (auto s : input) sum += s;
        float mean = float(sum) / kWindow;
        float prev = 0;
        for (int i = 0; i < kWindow; ++i) {
            float x = (i < int(input.size()) ? input[i] : 0) - mean;
            if (i == 0) prev = x;
            real[i] = (x - .97f * prev) * window[i];
            prev = x;
        }
        DSPSplitComplex z{real, imag};
        vDSP_fft_zip(fft, &z, 1, 9, kFFTDirection_Forward);
        vDSP_zvmags(&z, 1, power, 1, kBins);
        for (int i = 0; i < kBands; ++i) {
            float energy;
            vDSP_dotpr(weights[i], 1, power, 1, &energy, kBins);
            out[i] = std::max(energy, std::numeric_limits<float>::epsilon());
        }
        vvlogf(out, out, &kBands);
        for (int i = 0; i < kBands; ++i) out[i] = (out[i] - parameters.mean[i]) * parameters.inverseDeviation[i];
    }
};

} // namespace

Matrix features(const Parameters& parameters, Samples samples) {
    // One decoder input per 16 frames. Allow the recognizer to finish a
    // word even when the waveform stops immediately after the last vowel.
    int complete = samples.size() < kWindow ? 0 : (int(samples.size()) - kWindow) / kHop + 1;
    return featureFrames(parameters, samples, (complete + 96) / 16 * 16);
}

Matrix featureFrames(const Parameters& parameters, Samples samples, int frames) {
    static const FilterBank bank;
    Matrix f(frames, kBands);
    for (int i = 0; i < frames; ++i) {
        auto offset = std::min(samples.size(), size_t(i * kHop));
        bank.frame(parameters, samples.subspan(offset, std::min<size_t>(samples.size() - offset, kWindow)),
                   f[i]);
    }
    return f;
}

} // namespace asr
