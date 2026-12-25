#include "profile.h"
#include "streaming.h"

#include <Accelerate/Accelerate.h>
#include <algorithm>
#include <cassert>
#include <cmath>
#include <stdexcept>
#include <utility>
#ifdef ASR_EARLY_VOICE_EXPERIMENT
#include "worker_tuning.h"
#include <atomic>
#include <dispatch/dispatch.h>
#include <exception>
#endif

namespace asr {
namespace {

// 3x3 stride-two convolution with one zero cell of padding on each side.
// Only materialize a strip of the patch matrix at a time. The first skip time
// steps of the result stay zero.
Matrix subsample(const Matrix& x, int width, int channels, const Linear& weights, int skip) {
    int height = x.rows / width;
    int stride = std::max(4, channels);
    int outWidth = width / 2;
    Matrix y(height / 2 * outWidth, 256);
    constexpr int strip = 2048;
    for (int start = skip * outWidth; start < y.rows; start += strip) {
        int count = std::min(strip, y.rows - start);
        Matrix patches(count, 9 * stride);
        for (int i = 0; i < count; ++i) {
            int t = 2 * ((start + i) / outWidth), f = 2 * ((start + i) % outWidth);
            for (int j = 0; j < 9; ++j) {
                int r = t + j / 3 - 1, c = f + j % 3 - 1;
                if (r < 0 || r >= height || c < 0 || c >= width) continue;
                std::copy_n(x[r * width + c], channels, patches[i] + j * stride);
            }
        }
        Matrix tile = weights(std::move(patches));
        float zero = 0;
        vDSP_vthr(tile[0], 1, &zero, y[start], 1, tile.data.size());
    }
    return y;
}

// Drop the first skip acoustic rows without computing them. A skipped row of
// the second convolution is the only one that reads row 0 of the first.
Matrix frontend(const Model& m, const Matrix& input, int skip = 0) {
    Timer timer(Stage::frontend);
    Matrix x = input;
    x.rows *= kBands;
    x.cols = 1;
    x = subsample(x, kBands, 1, m.conv1, skip);
    x = subsample(x, kBands / 2, 256, m.conv2, skip);
    // The projection consumes channels first, then 20 frequency cells.
    Matrix flat(input.rows / 4 - skip, 256 * 20);
    for (int t = 0; t < flat.rows; ++t) vDSP_mtrans(x[(t + skip) * 20], 1, flat[t], 1, 256, 20);
    return m.convOut(std::move(flat));
}

void feedForward(Matrix& x, const Norm& norm, const Linear& up, const Linear& down) {
    Matrix hidden = up(norm(x));
    gelu(hidden[0], hidden.data.size());
    down.add(std::move(hidden), x);
}

void rotate(float* x, const float* cosines, const float* sines) {
    // The 110 real channels in a head are stored as two padded groups of 55.
    for (int i = 0; i < 55; ++i) {
        float a = x[i], b = x[i + 64];
        x[i] = a * cosines[i] - b * sines[i];
        x[i + 64] = b * cosines[i] + a * sines[i];
    }
    std::fill_n(x + 55, 9, 0.f);
    std::fill_n(x + 119, 9, 0.f);
}

// Consumes the query, key and value rows and returns the joined heads.
Matrix attention(Matrix& qkv, const float* rotary, float* history, int previous) {
    const int n = qkv.rows;
    const int total = previous + n;
    assert(n % 4 == 0 && total <= 8192);
    Matrix result(n, kHidden), scores(n, total);
    Timer timer(Stage::encoderAttention);
    for (int head = 0; head < 8; ++head) {
        float* q = qkv[0] + head * 128;
        float* k = q + kHidden;
        float* v = k + kHidden;
        for (int i = 0; i < n; ++i) {
            const float* cosines = rotary + (previous + i) * 55;
            const float* sines = cosines + 8192 * 55;
            rotate(q + i * qkv.cols, cosines, sines);
            rotate(k + i * qkv.cols, cosines, sines);
        }
        int stride = qkv.cols;
        if (history) {
            // Old keys are already rotated with their absolute positions.
            // Only append this group's keys and values. Queries are ephemeral.
            stride = 128;
            constexpr size_t block = size_t(AcousticState::kRows) * 128;
            float* keys = history + 2 * head * block;
            float* values = keys + block;
            for (int i = 0; i < n; ++i) {
                std::copy_n(k + i * qkv.cols, 128, keys + (previous + i) * stride);
                std::copy_n(v + i * qkv.cols, 128, values + (previous + i) * stride);
            }
            k = keys;
            v = values;
        }
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, n, total, 128, 1.f / std::sqrt(110.f), q,
                    qkv.cols, k, stride, 0, scores[0], total);
        for (int i = 0; i < n; ++i) {
            int visible = previous + (i / 4 + 1) * 4;
            softmax(scores[i], visible);
            std::fill(scores[i] + visible, scores[i] + total, 0.f);
        }
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, n, 128, total, 1, scores[0], total, v,
                    stride, 0, result[0] + head * 128, kHidden);
    }
    return result;
}

void attend(Matrix& x, const AcousticBlock& b, const float* rotary,
            float* history = nullptr, int previous = 0) {
    Matrix qkv = b.qkv(b.beforeAttention(x));
    b.attentionOut.add(attention(qkv, rotary, history, previous), x);
}

void convolve(Matrix& x, const AcousticBlock& b) {
    Matrix gate = b.gate(b.beforeConv(x));
    Matrix y(x.rows, kAcoustic);
    for (int i = 0; i < x.rows; ++i) {
        float* a = gate[i];
        float* z = a + kAcoustic;
        vDSP_vneg(z, 1, z, 1, kAcoustic);
        vvexpf(z, z, &kAcoustic);
        for (int c = 0; c < kAcoustic; ++c) a[c] /= 1.f + z[c];
    }
    // The five-tap depthwise convolution resets at each 160 ms boundary.
    // Kernel storage is [channel / 4][tap][channel % 4].
    for (int i = 0; i < x.rows; ++i) {
        float* dst = y[i];
        std::copy_n(b.bias, kAcoustic, dst);
        for (int tap = 0; tap < 5; ++tap) {
            int pos = i % 4 + tap - 2;
            if (pos < 0 || pos >= 4) continue;
            const float* a = gate[i + tap - 2];
            for (int c = 0; c < kAcoustic; ++c)
                dst[c] += a[c] * b.kernel[(c / 4 * 5 + tap) * 4 + c % 4];
        }
        b.afterDepthwise.apply(dst, dst);
    }
    gelu(y[0], y.data.size());
    b.pointwise.add(std::move(y), x);
}

// Everything in a block after its attention output has been added.
void finishBlock(Matrix& x, const AcousticBlock& b) {
    convolve(x, b);
    feedForward(x, b.beforeFF2, b.up2, b.down2);
    for (int i = 0; i < x.rows; ++i) b.final.apply(x[i], x[i]);
}

void transformBlocks(const Model& m, Matrix& x, AcousticState* state) {
    size_t layer = 0;
    for (const auto& b : m.encoder) {
        feedForward(x, b.beforeFF, b.up, b.down);
        if (state)
            attend(x, b, m.rotary, state->history[layer++].get(), state->rows - x.rows);
        else
            attend(x, b, m.rotary);
        finishBlock(x, b);
    }
    for (int i = 0; i < x.rows; ++i) m.encoderNorm.apply(x[i], x[i]);
}

#ifdef ASR_SEGMENT_EXPERIMENT
class NativeSegments final : public EncoderSegments {
    const Model& model;
    Matrix x{0, 0};

public:
    explicit NativeSegments(const Model& m) : model(m) {}
    void begin(const Matrix& input) override { x = input; }
    void end(Matrix& output) override { output = x; }
    void run(int segment, const Matrix* attention, Matrix* qkv) override {
        if (segment) {
            const auto& b = model.encoder[segment - 1];
            b.attentionOut.add(*attention, x);
            finishBlock(x, b);
        }
        if (segment < kCount - 1) {
            const auto& b = model.encoder[segment];
            feedForward(x, b.beforeFF, b.up, b.down);
            *qkv = b.qkv(b.beforeAttention(x));
        } else {
            for (int i = 0; i < x.rows; ++i) model.encoderNorm.apply(x[i], x[i]);
        }
    }
};

void transformSegments(const Model& m, Matrix& x, AcousticState& state) {
    auto& segments = *state.segments;
    const int previous = state.rows - x.rows;
    Matrix qkv(x.rows, 3 * kHidden);
    segments.begin(x);
    segments.run(0, nullptr, &qkv);
    for (int k = 1; k < EncoderSegments::kCount; ++k) {
        const Matrix result = attention(qkv, m.rotary, state.history[k - 1].get(), previous);
        segments.run(k, &result, k + 1 < EncoderSegments::kCount ? &qkv : nullptr);
    }
    segments.end(x);
}
#endif

#ifdef ASR_EARLY_VOICE_EXPERIMENT
// Calls body once for each index below count, on at most workers threads that
// take the next index when they are free. The projections inside do not split
// their work again. Rethrows the first exception after all threads have ended.
template <typename Body> void forEach(int count, int workers, const Body& body) {
    struct Work {
        const Body& body;
        const int count;
        std::atomic<int> next{0};
        std::atomic<bool> failed{false};
        std::exception_ptr error{};
    } work{body, count};
    const auto run = [](void* context, size_t) {
        auto& w = *static_cast<Work*>(context);
        const bool previous = std::exchange(catchingUp, false);
        try {
            for (int i; (i = w.next.fetch_add(1)) < w.count;) w.body(i);
        } catch (...) {
            // An exception must not leave a callback of the system.
            if (!w.failed.exchange(true)) w.error = std::current_exception();
            w.next = w.count;
        }
        catchingUp = previous;
    };
    workers = std::min(workers, count);
    if (workers > 1) dispatch_apply_f(size_t(workers), DISPATCH_APPLY_AUTO, &work, run);
    else run(&work, 0);
    if (work.error) std::rethrow_exception(work.error);
}
#endif

#ifdef ASR_STATE_EXPERIMENT
class NativeBlocks final : public EncoderGroup {
    const Model& model;
    const int first, last;
    std::array<std::unique_ptr<float[]>, 24> history;

public:
    NativeBlocks(const Model& m, int from, int to) : model(m), first(from), last(to) {
        if (from < 0 || from > to || to > int(history.size())) throw std::runtime_error("invalid encoder blocks");
        for (int i = from; i < to; ++i) history[i].reset(new float[size_t(AcousticState::kRows) * 2 * kHidden]);
    }
    void run(Matrix& x, int previous) override {
        for (int i = first; i < last; ++i) {
            const auto& b = model.encoder[i];
            feedForward(x, b.beforeFF, b.up, b.down);
            attend(x, b, model.rotary, history[i].get(), previous);
            finishBlock(x, b);
        }
        if (last == int(history.size()))
            for (int i = 0; i < x.rows; ++i) model.encoderNorm.apply(x[i], x[i]);
    }
#ifdef ASR_EARLY_VOICE_EXPERIMENT
    // run takes one group through all blocks, and so reads all weights again for
    // each group. This takes many groups through one block, which keeps its
    // weights and its history in the cache. Every call still gets the same four
    // rows, and attention runs in the same order, so all values are the same.
    bool rebuild(float* inputs, int rows, int workers) override {
        constexpr int kGroup = 4, kTile = 16;
        if (rows < 0 || rows % kGroup || rows > AcousticState::kRows) throw std::runtime_error("invalid encoder history");
        struct Group {
            Matrix x{kGroup, kAcoustic}, qkv{0, 0}, attended{0, 0};
        };
        const int groups = rows / kGroup;
        std::vector<Group> tile(size_t(std::min(groups, kTile)));
        for (int layer = first; layer < last; ++layer) {
            const auto& b = model.encoder[layer];
            for (int start = 0; start < groups; start += kTile) {
                const int count = std::min(kTile, groups - start);
                const auto rowsOf = [&](int i) { return inputs + size_t(start + i) * kGroup * kAcoustic; };
                forEach(count, workers, [&](int i) {
#ifdef EARLY_VOICE_TEST
                    if (rebuildFaultForTest > 0 && rebuildFaultForTest.fetch_sub(1) == 1) throw std::runtime_error("planned rebuild failure");
#endif
                    auto& g = tile[size_t(i)];
                    std::copy_n(rowsOf(i), g.x.data.size(), g.x[0]);
                    feedForward(g.x, b.beforeFF, b.up, b.down);
                    g.qkv = b.qkv(b.beforeAttention(g.x));
                });
                // Each group needs the keys and values of all earlier ones.
                for (int i = 0; i < count; ++i) {
                    auto& g = tile[size_t(i)];
                    g.attended = attention(g.qkv, model.rotary, history[layer].get(), (start + i) * kGroup);
                }
                if (layer + 1 == last) continue; // Nobody needs the output.
                forEach(count, workers, [&](int i) {
                    auto& g = tile[size_t(i)];
                    b.attentionOut.add(std::move(g.attended), g.x);
                    finishBlock(g.x, b);
                    std::copy_n(g.x[0], g.x.data.size(), rowsOf(i));
                });
            }
        }
        return true;
    }
#ifdef EARLY_VOICE_TEST
    const float* historyForTest(int block) const override { return history.at(size_t(block)).get(); }
#endif
#endif
};
#endif

Matrix transform(const Model& m, Matrix x, AcousticState* state) {
#ifdef ASR_STATE_EXPERIMENT
    if (state && state->group) {
        if (x.rows != 4) throw std::runtime_error("the encoder needs one 160 ms group");
        state->group->run(x, state->rows - x.rows);
    } else
#endif
#ifdef ASR_SEGMENT_EXPERIMENT
    if (state && state->segments) {
        if (x.rows != 4) throw std::runtime_error("segments need one 160 ms group");
        transformSegments(m, x, *state);
    } else
#endif
    transformBlocks(m, x, state);
    x.rows /= 4;
    x.cols *= 4;
    Timer timer(Stage::frontend);
    return m.audio(std::move(x));
}

} // namespace

#ifdef ASR_SEGMENT_EXPERIMENT
std::unique_ptr<EncoderSegments> nativeSegments(const Model& model) {
    return std::make_unique<NativeSegments>(model);
}
#endif

#ifdef ASR_STATE_EXPERIMENT
std::unique_ptr<EncoderGroup> nativeBlocks(const Model& model, int first, int last) {
    return std::make_unique<NativeBlocks>(model, first, last);
}
#endif

Matrix encode(const Model& m, const Matrix& input) {
    return transform(m, frontend(m, input), nullptr);
}

Matrix encodeNext(const Model& m, AcousticState& state, const Matrix& frames) {
    if (frames.rows <= 0 || frames.rows % 16 || frames.cols != kBands ||
        state.rows + frames.rows / 4 > AcousticState::kRows)
        throw std::runtime_error("invalid encoder stream length");
#ifdef ASR_STATE_EXPERIMENT
    if (!state.group) // A group keeps its own history.
#endif
    for (auto& layer : state.history) {
        if (!layer) layer.reset(new float[size_t(AcousticState::kRows) * 2 * kHidden]);
    }
    // Two 3x3 stride-two convolutions see feature rows 4t-3 through 4t+3.
    // Prepend four real frames for alignment, then skip the overlap row.
    const bool overlap = state.rows != 0;
    Matrix strip(overlap ? frames.rows + 4 : 0, kBands);
    if (overlap) {
        std::copy(state.left.begin(), state.left.end(), strip[0]);
        std::copy(frames.data.begin(), frames.data.end(), strip[4]);
    }
    Matrix x = frontend(m, overlap ? strip : frames, overlap);
    std::copy_n(frames[frames.rows - 4], state.left.size(), state.left.begin());
    state.rows += x.rows;
    return transform(m, std::move(x), &state);
}

} // namespace asr
