#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace asr {

using Samples = std::span<const int16_t>;
constexpr int kRate = 16000;
constexpr int kBands = 80;
constexpr int kAcoustic = 880;
constexpr int kHidden = 1024;
constexpr int kPositions = 2048;
constexpr int kVocab = 64000;

// Calibration read with the weights. The file form is this exact sequence of
// little-endian floats, so it can be mapped and copied without parsing.
struct Parameters {
    float mean[kBands], inverseDeviation[kBands];
    float decoderScale[12][4];
    float frontScale, audioScale;
    float acousticScale[24][8];
};
static_assert(sizeof(Parameters) == 402 * sizeof(float));

struct DataError : std::runtime_error {
    bool missing;
    DataError(bool absent, const std::string& reason) : std::runtime_error(reason), missing(absent) {}
};

// Map a read-only file and check its size and SHA-256 on the mapping itself.
std::shared_ptr<const uint8_t> mapVerified(const std::filesystem::path& path, size_t bytes,
                                           std::string_view sha256);

// The pieces point into data, which must outlive them.
std::vector<std::string_view> readVocabulary(std::span<const uint8_t> data);

// Row-major throughout. One row is one acoustic time step or one decoder input.
struct Matrix {
    int rows, cols;
    std::vector<float> data;

    Matrix(int r, int c) : rows(r), cols(c), data(size_t(r) * c) {}
    float* operator[](int i) { return data.data() + size_t(i) * cols; }
    const float* operator[](int i) const { return data.data() + size_t(i) * cols; }
};

struct Norm {
    int width;
    const float *gain, *shift;
    void apply(const float* src, float* dst) const;
    Matrix operator()(const Matrix& x) const;
};

struct Linear {
    int in, out, bits;
    const float *bias, *sums;
    const uint8_t* tiles;
    float inputScale;
    void expand(float* dst) const;
    Matrix operator()(Matrix x) const;
    void add(Matrix x, Matrix& residual) const;
};

// The autoregressive decoder reuses these matrices at every step. Keep
// them in their original 4-bit form to minimize memory traffic.
struct PackedLinear {
    int in, out;
    const float *bias, *sums;
    const uint8_t* tiles;
    float inputScale;
    void embedding(int token, float* dst) const;
    // One row, or two that share a single pass over the weights.
    void vectors(const float* x, float* y, int rows, bool residual = false) const;
    void vector(const float* x, float* y, bool residual = false) const { vectors(x, y, 1, residual); }
};

struct AcousticBlock {
    Norm beforeFF, beforeAttention, beforeConv, afterDepthwise, beforeFF2, final;
    Linear up, down, qkv, attentionOut, gate, pointwise, up2, down2;
    const float *kernel, *bias;
};

struct DecoderBlock {
    Norm beforeAttention, beforeFF;
    PackedLinear qkv, attentionOut, up, down;
};

struct Model {
#ifdef ASR_EXTERNAL_DATA
    struct Data {
        std::array<std::shared_ptr<const uint8_t>, 5> shards;
        std::shared_ptr<const uint8_t> vocabulary;
        size_t vocabularyBytes;
        Parameters parameters;
    };
    explicit Model(Data data);
    std::shared_ptr<const uint8_t> vocabularyFile;
    std::vector<std::string_view> pieces;
#else
    explicit Model(const std::filesystem::path& directory);
    // Standalone bundles can supply the five verified shards directly.
    struct ShardDirectory { std::filesystem::path path; };
    explicit Model(const ShardDirectory& shards);
#endif

    // Views below point into the mappings.
    Model(const Model&) = delete;
    Model& operator=(const Model&) = delete;

    Parameters parameters;
    // Keep the read-only model mappings alive for all the views below.
    std::array<std::shared_ptr<const uint8_t>, 5> files;
    const int8_t* position;
    const float *positionScale, *positionBias, *rotary;
    Linear conv1, conv2, convOut, audio;
    PackedLinear tokens;
    std::array<AcousticBlock, 24> encoder;
    std::array<DecoderBlock, 12> decoder;
    Norm encoderNorm, decoderNorm;

private:
    void bind();
};

void gelu(float* x, int n);
void softmax(float* x, int n);

Matrix features(const Parameters& parameters, Samples samples);
Matrix encode(const Model& model, const Matrix& input);
std::string decode(const Model& model, const Matrix& audio);
std::string transcribe(const Model& model, Samples samples);

} // namespace asr
