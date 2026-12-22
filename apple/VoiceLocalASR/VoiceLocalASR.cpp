#include "VoiceLocalASR.h"
#include "dot_product.h"
#include "streaming.h"
#include "text.h"
#include "worker_tuning.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>

struct VoiceASR {
    asr::Model model;
    asr::Stream stream;
    std::string delta;
    size_t seen = 0, emitted = 0;
    int samples = 0, quiet = 0;

    explicit VoiceASR(const char* path)
        : model(asr::Model::ShardDirectory{path}), stream(model) {}

    void append(std::string_view raw) {
        if (seen == raw.size()) return;
        // Pieces can split a Unicode scalar. The stable prefix never shrinks.
        auto text = asr::oneLine(raw);
        delta.append(text, emitted);
        emitted = text.size();
        seen = raw.size();
    }

    void boundary() {
        append(stream.finish());
        seen = emitted = samples = quiet = 0;
    }

    void push(asr::Samples block) {
        // Blocks are <= 20 ms, so a single push can produce at most one group.
        if (stream.needsBoundary()) boundary();
        for (auto sample : block) {
            if (sample < -200 || sample > 200)
                quiet = 0;
            else
                ++quiet;
        }
        samples += int(block.size());
        append(stream.push(block));
        // Bound KV memory on indefinite recordings. Prefer a pause, and flush
        // only the current context. Partial results are emitted as we go.
        if ((samples >= 10 * asr::kRate && quiet >= asr::kRate / 2) || samples >= 30 * asr::kRate)
            boundary();
    }
};

VoiceASR* voiceasr_open(const char* directory) {
    if (!directory) return nullptr;
    try {
        return new VoiceASR(directory);
    } catch (...) {
        return nullptr;
    }
}

const char* voiceasr_push(VoiceASR* ctx, const void* pcm, size_t bytes) {
    if (!ctx || (!pcm && bytes) || bytes % 2) return nullptr;
    try {
        ctx->delta.clear();
        auto* input = static_cast<const unsigned char*>(pcm);
        int16_t block[asr::kRate / 50];
        while (bytes) {
            const size_t n = std::min(bytes, sizeof(block));
            std::memcpy(block, input, n); // Swift Data may be unaligned.
            ctx->push({block, n / 2});
            input += n;
            bytes -= n;
        }
        return ctx->delta.c_str();
    } catch (...) {
        voiceasr_cancel(ctx);
        return nullptr;
    }
}

const char* voiceasr_finish(VoiceASR* ctx) {
    if (!ctx) return nullptr;
    try {
        ctx->delta.clear();
        ctx->boundary();
        return ctx->delta.c_str();
    } catch (...) {
        voiceasr_cancel(ctx);
        return nullptr;
    }
}

void voiceasr_cancel(VoiceASR* ctx) {
    if (!ctx) return;
    ctx->stream.reset();
    ctx->delta.clear();
    ctx->seen = ctx->emitted = ctx->samples = ctx->quiet = 0;
}

void voiceasr_close(VoiceASR* ctx) { delete ctx; }
int voiceasr_has_dot_product() { return asr::hasHardwareDot(); }
int voiceasr_workers() { return asr::workerCount(); }
