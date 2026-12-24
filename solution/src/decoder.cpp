#include "streaming.h"

#include <Accelerate/Accelerate.h>
#if defined(ASR_EXTERNAL_DATA)
// The vocabulary belongs to the model and is read from a verified file.
#elif defined(VOICEASR_STATIC_VOCAB)
extern "C" const unsigned char voiceasr_vocab[];
extern "C" const size_t voiceasr_vocab_size;
#else
#include <mach-o/getsect.h>
#include <mach-o/ldsyms.h>
#endif

#include <algorithm>
#include <stdexcept>
#include <string_view>

namespace asr {

// A BPE piece can end halfway through a UTF-8 character. Keep its exact bytes
// until after concatenation.
std::vector<std::string_view> readVocabulary(std::span<const uint8_t> data) {
    const auto* p = data.data();
    const auto* end = p + data.size();
    std::vector<std::string_view> pieces(kVocab);
    for (auto& text : pieces) {
        if (end - p < 2) throw std::runtime_error("truncated vocabulary");
        int size = p[0] + 256 * p[1];
        p += 2;
        if (end - p < size) throw std::runtime_error("truncated vocabulary entry");
        text = {reinterpret_cast<const char*>(p), size_t(size)};
        p += size;
    }
    if (p != end) throw std::runtime_error("unexpected vocabulary size");
    return pieces;
}

namespace {

#ifndef ASR_EXTERNAL_DATA
// These builds embed the model vocabulary as data that lives with the process.
const std::vector<std::string_view>& embeddedVocabulary() {
#ifdef VOICEASR_STATIC_VOCAB
    static const auto pieces = readVocabulary({voiceasr_vocab, voiceasr_vocab_size});
#else
    static const auto pieces = [] {
        unsigned long length = 0;
        auto* p = getsectiondata(&_mh_execute_header, "__TEXT", "__asrvocab", &length);
        if (!p) throw std::runtime_error("missing vocabulary section");
        return readVocabulary({p, size_t(length)});
    }();
#endif
    return pieces;
}
#endif

constexpr int kMaxPieces = 5;
constexpr int kBlank = 64;

class Decoder {
    const Model& model;
    int position = 0;
    int capacity;
    std::unique_ptr<float[]> cache;
    std::vector<float> logits, score;

    void attention(int layer, const float* qkv, float* output) {
        float* keys = cache.get() + 2 * layer * capacity * kHidden;
        float* values = keys + capacity * kHidden;
        std::copy_n(qkv + kHidden, kHidden, keys + position * kHidden);
        std::copy_n(qkv + 2 * kHidden, kHidden, values + position * kHidden);
        int n = position + 1;
        for (int c = 0; c < kHidden; c += 64) {
            cblas_sgemv(CblasRowMajor, CblasNoTrans, n, 64, 1.f / 8, keys + c, kHidden, qkv + c, 1, 0,
                        score.data(), 1);
            softmax(score.data(), n);
            cblas_sgemv(CblasRowMajor, CblasTrans, n, 64, 1, values + c, kHidden, score.data(), 1, 0,
                        output + c, 1);
        }
    }

public:
    Decoder(const Model& m, int frames)
        : model(m), capacity(std::min(kPositions, frames * (1 + kMaxPieces))),
          cache(new float[m.decoder.size() * 2 * capacity * kHidden]), logits(kVocab), score(capacity) {}

    void reset() { position = 0; }
    int remaining() const { return capacity - position; }

    int step(const float* embedding, bool predict = true) {
        if (position >= capacity) throw std::runtime_error("decoder context exhausted");
        alignas(64) float x[kHidden], tmp[kHidden], qkv[3 * kHidden], hidden[4096];
        const auto* p = model.position + position * kHidden;
        for (int i = 0; i < kHidden; ++i)
            x[i] =
                embedding[i] + (p[i] * model.positionScale[position] + model.positionBias[position]);

        for (size_t i = 0; i < model.decoder.size(); ++i) {
            const auto& b = model.decoder[i];
            b.beforeAttention.apply(x, tmp);
            b.qkv.vector(tmp, qkv);
            attention(i, qkv, tmp);
            b.attentionOut.vector(tmp, x, true);
            b.beforeFF.apply(x, tmp);
            b.up.vector(tmp, hidden);
            gelu(hidden, 4096);
            b.down.vector(hidden, x, true);
        }
        ++position;
        if (!predict) return kBlank;
        model.decoderNorm.apply(x, tmp);
        model.tokens.vector(tmp, logits.data());
        return int(std::max_element(logits.begin(), logits.end()) - logits.begin());
    }
};

void consume(const Model& model, Decoder& decoder, const Matrix& audio, std::string& result,
             bool more) {
#ifdef ASR_EXTERNAL_DATA
    const auto& pieces = model.pieces;
#else
    const auto& pieces = embeddedVocabulary();
#endif
    alignas(64) float blank[kHidden], embedding[kHidden];
    model.tokens.embedding(kBlank, blank);
    for (int t = 0; t < audio.rows; ++t) {
        int token = decoder.step(audio[t]);
        for (int n = 0; n < kMaxPieces; ++n) {
            if (token <= 2) break;
            if (token == kBlank) {
                // Blank is a real decoder input. It advances the position and
                // KV history, but emits no text and requests the next chunk.
                if (more || t + 1 < audio.rows) decoder.step(blank, false);
                break;
            }
            // Special slots 7..29 contain actual numerals. Other low IDs
            // are control markers or reserved for auxiliary input.
            if ((token >= 7 && token < 30) || token >= 512) result += pieces[token];
            model.tokens.embedding(token, embedding);
            token = decoder.step(embedding);
        }
    }
}

} // namespace

std::string decode(const Model& model, const Matrix& audio) {
    Decoder decoder(model, audio.rows);
    std::string result;
    consume(model, decoder, audio, result, false);
    return result;
}

struct Stream::Impl {
    const Model& model;
    Decoder decoder;
    AcousticState acoustic;
    std::vector<int16_t> pending;
    std::string text;

    explicit Impl(const Model& m) : model(m), decoder(m, kPositions) {}

    void accept(Samples input, int frames, bool more) {
        auto embedding = encodeNext(model, acoustic, featureFrames(model.parameters, input, frames));
        consume(model, decoder, embedding, text, more);
    }
};

Stream::Stream(const Model& m) : impl(std::make_unique<Impl>(m)) {}
Stream::~Stream() = default;

const std::string& Stream::push(Samples input) {
    auto& s = *impl;
    constexpr size_t hop = 16 * 160;
    constexpr size_t required = hop + (400 - 160); // Last 25 ms FFT window.
    auto& pending = s.pending;
    if (size_t(s.acoustic.rows / 4) * hop + pending.size() + input.size() > 48 * kRate)
        throw std::runtime_error("stream needs an utterance boundary");
    pending.insert(pending.end(), input.begin(), input.end());
    size_t offset = 0;
    while (pending.size() - offset >= required) {
        s.accept(Samples(pending).subspan(offset, required), 16, true);
        offset += hop;
    }
    if (offset) pending.erase(pending.begin(), pending.begin() + offset);
    return s.text;
}

bool Stream::needsBoundary() const {
    return impl->decoder.remaining() < 7 * 4 * (1 + kMaxPieces);
}

void Stream::reset() {
    impl->pending.clear();
    impl->text.clear();
    impl->acoustic.reset();
    impl->decoder.reset();
}

std::string Stream::finish() {
    auto& s = *impl;
    // Six zero-padded groups release delayed tokens. There are always fewer
    // than sixteen complete feature frames left. Never replay prior speech.
    if (!s.pending.empty() || s.acoustic.rows) {
        for (int i = 0; i < 6; ++i) {
            size_t offset = std::min(s.pending.size(), size_t(i * 16 * 160));
            s.accept(Samples(s.pending).subspan(offset), 16, i != 5);
        }
    }
    std::string result;
    result.swap(s.text);
    reset();
    return result;
}

} // namespace asr
