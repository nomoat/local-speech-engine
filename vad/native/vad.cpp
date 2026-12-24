#include "vad.h"

#include <Accelerate/Accelerate.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

namespace vad {
namespace {

constexpr int kBands = 84, kFFT = 512, kBins = kFFT / 2 + 1, kRate = 16000;
constexpr int kHidden = 64, kLayers = 3, kTaps = 13, kPool = 6, kPooled = 12;
constexpr int kInput = kHidden * kPooled;

// Calibration of the audio front end. Keep equal to vad/infer.py.
constexpr double kBeta = 4, kReference = 10, kFloor = 1e-7, kScale = .6, kRange = .075;
constexpr int kStationary = 6;

// Byte offsets of the tensors in model.safetensors, all aligned to four bytes.
struct Weights {
    std::shared_ptr<const uint8_t> file;
    const float* at(size_t offset) const { return reinterpret_cast<const float*>(file.get() + offset); }
    const float* conv() const { return at(1140572); }
    const float* convBias() const { return at(1140316); }
    const float* fc() const { return at(135516); }
    const float* fcBias() const { return at(151900); }
    const float* out() const { return at(135256); }
    const float* outBias() const { return at(135512); }
};
struct Recurrent { size_t input, hidden, bias; };
constexpr Recurrent kRecurrent[kLayers] = {
    {353884, 288348, 286300}, {220764, 155228, 153180}, {69720, 4184, 2136}};
struct Batch { size_t weight, bias, mean, variance; };
constexpr Batch kFirst{1143900, 1144668, 1144412, 1144156};
constexpr Batch kSecond{152156, 152924, 152668, 152412};

double bessel(double x) {
    double sum = 1, term = 1;
    for (int k = 1; k < 40; ++k) {
        term *= (x / 2 / k) * (x / 2 / k);
        sum += term;
    }
    return sum;
}

struct FilterBank {
    FFTSetupD fft;
    std::array<double, kWindow> window;
    std::array<std::array<double, kBins>, kBands> weights;

    FilterBank() : fft(vDSP_create_fftsetupD(9, kFFTRadix2)) {
        if (!fft) throw std::runtime_error("cannot initialize FFT");
        const double middle = (kWindow - 1) / 2.;
        for (int i = 0; i < kWindow; ++i) {
            const double r = (i - middle) / middle;
            window[i] = bessel(kBeta * std::sqrt(std::max(0., 1 - r * r))) / bessel(kBeta);
        }
        const double top = 15 + 27 * std::log(8.) / std::log(6.4);
        std::array<double, kBands + 2> hz;
        for (int i = 0; i < kBands + 2; ++i) {
            const double mel = top * i / (kBands + 1);
            hz[i] = mel < 15 ? mel / .015 : 1000 * std::pow(6.4, (mel - 15) / 27);
        }
        for (int b = 0; b < kBands; ++b) {
            for (int k = 0; k < kBins; ++k) {
                const double f = double(k) * kRate / kFFT;
                const double up = (f - hz[b]) / (hz[b + 1] - hz[b]);
                const double down = (hz[b + 2] - f) / (hz[b + 2] - hz[b + 1]);
                const double w = std::max(0., std::min(up, down)) * 2 / (hz[b + 2] - hz[b]);
                weights[b][k] = float(w); // infer.py keeps the bank in single precision.
            }
        }
    }
    ~FilterBank() { vDSP_destroy_fftsetupD(fft); }
};

float sigmoid(float x) { return 1 / (1 + std::exp(-x)); }

} // namespace

struct Detector::Impl {
    Weights weights;
    std::vector<int16_t> samples;
    std::array<std::array<double, kBands>, kStationary> energies{};
    std::array<std::array<float, kHidden>, kLayers> h{}, c{};

    void features(const int16_t* input, float* output) {
        static const FilterBank bank;
        double real[kFFT]{}, imag[kFFT]{}, power[kBins];
        for (int i = 0; i < kWindow; ++i) real[i] = input[i] / 32768. * bank.window[i];
        DSPDoubleSplitComplex z{real, imag};
        vDSP_fft_zipD(bank.fft, &z, 1, 9, kFFTDirection_Forward);
        vDSP_zvmagsD(&z, 1, power, 1, kBins);

        // Attenuate near-constant spectra from this frame and the five before it.
        std::rotate(energies.begin(), energies.begin() + 1, energies.end());
        auto& energy = energies.back();
        double low = 0, high = 0;
        for (int b = 0; b < kBands; ++b) {
            vDSP_dotprD(bank.weights[b].data(), 1, power, 1, &energy[b], kBins);
            energy[b] /= kReference;
            double minimum = energy[b], maximum = energy[b];
            for (const auto& frame : energies) {
                minimum = std::min(minimum, frame[b]);
                maximum = std::max(maximum, frame[b]);
            }
            low += minimum;
            high += maximum;
        }
        const double change = 1 - low / std::max(high, kFloor);
        const double gain = std::clamp(change / kRange - 1, 0., 1.);
        for (int b = 0; b < kBands; ++b)
            output[b] = float(kScale * 10 * std::log10(std::max(energy[b] * gain, kFloor)));
    }

    void normalize(const Batch& batch, float* x) const {
        const float *w = weights.at(batch.weight), *b = weights.at(batch.bias);
        const float *mean = weights.at(batch.mean), *variance = weights.at(batch.variance);
        for (int i = 0; i < kHidden; ++i)
            x[i] = (x[i] - mean[i]) * (w[i] / std::sqrt(variance[i] + 1e-3f)) + b[i];
    }

    float score(const float* input) {
        float x[kInput];
        for (int channel = 0; channel < kHidden; ++channel) {
            const float* taps = weights.conv() + channel * kTaps;
            const float bias = weights.convBias()[channel];
            for (int pool = 0; pool < kPooled; ++pool) {
                float best = 0; // Includes the ReLU.
                for (int i = 0; i < kPool; ++i) {
                    float sum;
                    vDSP_dotpr(taps, 1, input + pool * kPool + i, 1, &sum, kTaps);
                    best = std::max(best, sum + bias);
                }
                x[channel * kPooled + pool] = best;
            }
        }
        const float* source = x;
        for (int layer = 0; layer < kLayers; ++layer) {
            const auto& offsets = kRecurrent[layer];
            const int width = layer ? kHidden : kInput;
            const float* bias = weights.at(offsets.bias);
            float gates[4 * kHidden];
            for (int i = 0; i < 4 * kHidden; ++i) gates[i] = bias[i] + bias[4 * kHidden + i];
            cblas_sgemv(CblasRowMajor, CblasNoTrans, 4 * kHidden, width, 1, weights.at(offsets.input), width,
                        source, 1, 1, gates, 1);
            cblas_sgemv(CblasRowMajor, CblasNoTrans, 4 * kHidden, kHidden, 1, weights.at(offsets.hidden),
                        kHidden, h[layer].data(), 1, 1, gates, 1);
            for (int i = 0; i < kHidden; ++i) { // Input, output, forget, candidate.
                c[layer][i] = sigmoid(gates[2 * kHidden + i]) * c[layer][i] +
                              sigmoid(gates[i]) * std::tanh(gates[3 * kHidden + i]);
                h[layer][i] = sigmoid(gates[kHidden + i]) * std::tanh(c[layer][i]);
            }
            source = h[layer].data();
        }
        float y[kHidden], z[kHidden];
        std::copy_n(source, kHidden, y);
        normalize(kFirst, y);
        std::copy_n(weights.fcBias(), kHidden, z);
        cblas_sgemv(CblasRowMajor, CblasNoTrans, kHidden, kHidden, 1, weights.fc(), kHidden, y, 1, 1, z, 1);
        normalize(kSecond, z);
        float result = *weights.outBias();
        for (int i = 0; i < kHidden; ++i) result += std::max(z[i], 0.f) * weights.out()[i];
        return sigmoid(result);
    }
};

Detector::Detector(std::shared_ptr<const uint8_t> file) : impl(std::make_unique<Impl>()) {
    impl->weights.file = std::move(file);
}
Detector::~Detector() = default;

size_t Detector::pending(size_t count) const {
    const size_t total = impl->samples.size() + count;
    return total < kWindow ? 0 : (total - kWindow) / kHop + 1;
}

void Detector::push(std::span<const int16_t> input, std::vector<float>& scores) {
    auto& s = impl->samples;
    s.insert(s.end(), input.begin(), input.end());
    size_t offset = 0;
    for (; s.size() - offset >= kWindow; offset += kHop) {
        float frame[kBands];
        impl->features(s.data() + offset, frame);
        scores.push_back(impl->score(frame));
    }
    s.erase(s.begin(), s.begin() + ptrdiff_t(offset));
}

void Detector::reset() {
    impl->samples.clear();
    impl->energies = {};
    impl->h = {};
    impl->c = {};
}

} // namespace vad
