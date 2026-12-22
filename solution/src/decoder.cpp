#include "engine.h"

#include <Accelerate/Accelerate.h>
#include <mach-o/getsect.h>
#include <mach-o/ldsyms.h>

#include <algorithm>
#include <stdexcept>
#include <string_view>

namespace asr {
namespace {

// A BPE piece can end halfway through a UTF-8 character. Keep its exact bytes
// until after concatenation. The build embeds the model vocabulary as data.
std::vector<std::string_view> readVocabulary() {
    unsigned long length = 0;
    auto* p = getsectiondata(&_mh_execute_header, "__TEXT", "__asrvocab", &length);
    if (!p) throw std::runtime_error("missing vocabulary section");
    auto* end = p + length;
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

constexpr int kMaxPieces = 5;
constexpr int kBlank = 64;

class Decoder {
    const Model& model;
    int position = 0;
    int capacity;
    std::vector<float> cache, logits, score;

    void attention(int layer, const float* qkv, float* output) {
        float* keys = cache.data() + 2 * layer * capacity * kHidden;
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
          cache(m.decoder.size() * 2 * capacity * kHidden), logits(kVocab), score(capacity) {}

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

} // namespace

std::string decode(const Model& model, const Matrix& audio) {
    static const auto pieces = readVocabulary();
    Decoder decoder(model, audio.rows);
    alignas(64) float blank[kHidden], embedding[kHidden];
    model.tokens.embedding(kBlank, blank);
    std::string result;
    for (int t = 0; t < audio.rows; ++t) {
        int token = decoder.step(audio[t]);
        for (int n = 0; n < kMaxPieces; ++n) {
            if (token <= 2) break;
            if (token == kBlank) {
                // Blank is a real decoder input. It advances the position and
                // KV history, but emits no text and requests the next chunk.
                if (t + 1 < audio.rows) decoder.step(blank, false);
                break;
            }
            // Special slots 7..29 contain actual numerals. Other low IDs
            // are control markers or reserved for auxiliary input.
            if ((token >= 7 && token < 30) || token >= 512) result += pieces[token];
            model.tokens.embedding(token, embedding);
            token = decoder.step(embedding);
        }
    }
    return result;
}

} // namespace asr
