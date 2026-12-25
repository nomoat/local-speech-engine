#include "profile.h"
#include "streaming.h"
#include "worker_tuning.h"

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
#include <chrono>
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
    // Each head has contiguous rows: [layer][key or value][head][position][64].
    std::unique_ptr<float[]> cache;
    std::vector<float> logits, score;
    float blank[kHidden];
    bool blankWaiting = false;

    void attention(int layer, int row, const float* qkv, float* output) {
        const size_t block = size_t(capacity) * 64;
        float* keys = cache.get() + 2 * layer * block * 16;
        float* values = keys + block * 16;
        const int n = row + 1;
        for (int c = 0; c < kHidden; c += 64, keys += block, values += block) {
            std::copy_n(qkv + kHidden + c, 64, keys + size_t(row) * 64);
            std::copy_n(qkv + 2 * kHidden + c, 64, values + size_t(row) * 64);
            cblas_sgemv(CblasRowMajor, CblasNoTrans, n, 64, 1.f / 8, keys, 64, qkv + c, 1, 0,
                        score.data(), 1);
            softmax(score.data(), n);
            cblas_sgemv(CblasRowMajor, CblasTrans, n, 64, 1, values, 64, score.data(), 1, 0,
                        output + c, 1);
        }
    }

    // Two known inputs share every pass over the weights. Rows in a layer are
    // independent except for attention, which appends them in order.
    void advance(const float* const* embeddings, int rows, float* x) {
        if (position + rows > capacity) throw std::runtime_error("decoder context exhausted");
        alignas(64) float tmp[2 * kHidden], qkv[2 * 3 * kHidden], hidden[2 * 4096];
        for (int r = 0; r < rows; ++r) {
            const int at = position + r;
            const auto* p = model.position + at * kHidden;
            for (int i = 0; i < kHidden; ++i)
                x[r * kHidden + i] =
                    embeddings[r][i] + (p[i] * model.positionScale[at] + model.positionBias[at]);
        }
        for (size_t i = 0; i < model.decoder.size(); ++i) {
            const auto& b = model.decoder[i];
            for (int r = 0; r < rows; ++r) b.beforeAttention.apply(x + r * kHidden, tmp + r * kHidden);
            {
                Timer timer(Stage::decoderProjection);
                b.qkv.vectors(tmp, qkv, rows);
            }
            {
                Timer timer(Stage::decoderAttention);
                for (int r = 0; r < rows; ++r)
                    attention(int(i), position + r, qkv + r * 3 * kHidden, tmp + r * kHidden);
            }
            {
                Timer timer(Stage::decoderProjection);
                b.attentionOut.vectors(tmp, x, rows, true);
            }
            for (int r = 0; r < rows; ++r) b.beforeFF.apply(x + r * kHidden, tmp + r * kHidden);
            {
                Timer timer(Stage::decoderProjection);
                b.up.vectors(tmp, hidden, rows);
            }
            gelu(hidden, rows * 4096);
            {
                Timer timer(Stage::decoderProjection);
                b.down.vectors(hidden, x, rows, true);
            }
        }
        position += rows;
        if (profiling()) {
            count(profile.decoderRows, rows);
            count(profile.decoderPasses, 1);
        }
    }

public:
    Decoder(const Model& m, int frames)
        : model(m), capacity(std::min(kPositions, frames * (1 + kMaxPieces))),
          cache(new float[m.decoder.size() * 2 * capacity * kHidden]), logits(kVocab), score(capacity) {
        model.tokens.embedding(kBlank, blank);
    }

    void reset() {
        position = 0;
        blankWaiting = false;
    }
    int remaining() const { return capacity - position - blankWaiting; }

    // Blank is a real decoder input. It advances the position and KV history,
    // but its own prediction is never used. Hold it until the next audio
    // embedding arrives and process both together.
    void addBlank() { blankWaiting = true; }

    int step(const float* embedding) {
        alignas(64) float x[2 * kHidden], normalized[kHidden];
        const float* rows[2] = {blank, embedding};
        const int count = 1 + blankWaiting;
        advance(rows + 2 - count, count, x);
        blankWaiting = false;
        Timer timer(Stage::head);
        model.decoderNorm.apply(x + (count - 1) * kHidden, normalized);
        model.tokens.vector(normalized, logits.data());
        return int(std::max_element(logits.begin(), logits.end()) - logits.begin());
    }
};

void consume(const Model& model, Decoder& decoder, const Matrix& audio, std::string& result) {
#ifdef ASR_EXTERNAL_DATA
    const auto& pieces = model.pieces;
#else
    const auto& pieces = embeddedVocabulary();
#endif
    alignas(64) float embedding[kHidden];
    for (int t = 0; t < audio.rows; ++t) {
        int token = decoder.step(audio[t]);
        for (int n = 0; n < kMaxPieces; ++n) {
            if (token <= 2) break;
            if (token == kBlank) {
                // Emits no text and requests the next chunk.
                decoder.addBlank();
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

// Audio is waiting when more of it is already here, or when this group starts
// right after the previous one. At 160 ms per group, a stream that keeps up
// has a longer gap. This also detects callers that queue small blocks.
constexpr auto kIdleGap = std::chrono::milliseconds(32);

struct CatchUp {
    const bool previous = catchingUp;
    explicit CatchUp(bool value) { catchingUp = value; }
    ~CatchUp() { catchingUp = previous; }
};

} // namespace

std::string decode(const Model& model, const Matrix& audio) {
    Decoder decoder(model, audio.rows);
    std::string result;
    consume(model, decoder, audio, result);
    return result;
}

struct Stream::Impl {
    const Model& model;
    Decoder decoder;
    AcousticState acoustic;
    std::vector<int16_t> pending;
    std::string text;
    using Clock = std::chrono::steady_clock;
    Clock::time_point finished{};

    explicit Impl(const Model& m) : model(m), decoder(m, kPositions) {}

    void accept(Samples input, int frames, bool waiting) {
        const CatchUp mode(waiting || Clock::now() - finished < kIdleGap);
        {
            Timer total(profile.total), cpu(profile.callerCPU, CLOCK_THREAD_CPUTIME_ID);
            if (profiling()) {
                count(profile.groups, 1);
                count(profile.catchUpGroups, catchingUp);
            }
            Matrix mel = [&] {
                Timer timer(Stage::features);
                return featureFrames(model.parameters, input, frames);
            }();
            consume(model, decoder, encodeNext(model, acoustic, mel), text);
        }
        finished = Clock::now();
    }
};

Stream::Stream(const Model& m) : impl(std::make_unique<Impl>(m)) {}
Stream::~Stream() = default;

#ifdef ASR_SEGMENT_EXPERIMENT
void Stream::use(EncoderSegments* segments) { impl->acoustic.segments = segments; }
#endif
#ifdef ASR_STATE_EXPERIMENT
void Stream::use(EncoderGroup* group) { impl->acoustic.group = group; }
#endif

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
        const bool waiting = pending.size() - offset >= required + hop;
        s.accept(Samples(pending).subspan(offset, required), 16, waiting);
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
            s.accept(Samples(s.pending).subspan(offset), 16, true);
        }
    }
    std::string result;
    result.swap(s.text);
    reset();
    return result;
}

} // namespace asr
