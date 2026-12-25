#include "LocalSpeechTrial.h"
#include "dot_product.h"
#include "profile.h"
#include "streaming.h"
#include "text.h"
#include "vad.h"
#include "worker_tuning.h"

#include <algorithm>
#include <cstring>
#include <new>
#include <string>

namespace {

struct Data {
    std::shared_ptr<const uint8_t> detector;
    asr::Model speech;
    Data(std::shared_ptr<const uint8_t> vad, asr::Model::Data data)
        : detector(std::move(vad)), speech(std::move(data)) {}
};

std::shared_ptr<const Data> load(const std::filesystem::path& folder, int& file) {
    std::shared_ptr<const uint8_t> detector;
    asr::Model::Data data{};
    size_t shard = 0;
    for (int i = 0; i < lst_file_count(); ++i) {
        file = i;
        const auto& entry = *lst_file(i);
        const std::string name = entry.name;
        auto mapped = asr::mapVerified(folder / name, size_t(entry.bytes), entry.sha256);
        if (name == "parameters.bin") {
            if (entry.bytes != sizeof(data.parameters)) throw std::logic_error("calibration size");
            std::memcpy(&data.parameters, mapped.get(), sizeof(data.parameters));
        } else if (name == "vocab.bin") {
            data.vocabulary = std::move(mapped);
            data.vocabularyBytes = size_t(entry.bytes);
        } else if (name == "vad.safetensors") {
            if (entry.bytes != vad::kWeightBytes) throw std::logic_error("detector size");
            detector = std::move(mapped);
        } else {
            // The manifest lists the five shards in order.
            data.shards.at(shard++) = std::move(mapped);
        }
    }
    file = -1;
    if (!detector || !data.vocabulary || shard != data.shards.size())
        throw std::logic_error("incomplete data manifest");
    return std::make_shared<const Data>(std::move(detector), std::move(data));
}

} // namespace

struct LSTModel { std::shared_ptr<const Data> data; };

struct LSTDetector {
    std::shared_ptr<const Data> data;
    vad::Detector detector;
    std::vector<float> scores;
    explicit LSTDetector(std::shared_ptr<const Data> d) : data(std::move(d)), detector(data->detector) {}
};

struct LSTRecognizer {
    std::shared_ptr<const Data> data;
    asr::Stream stream;
#ifdef ASR_SEGMENT_EXPERIMENT
    std::shared_ptr<asr::EncoderSegments> segments;
#endif
#ifdef ASR_STATE_EXPERIMENT
    std::shared_ptr<asr::EncoderGroup> group;
#endif
    std::string delta;
    size_t seen = 0, emitted = 0;
    explicit LSTRecognizer(std::shared_ptr<const Data> d) : data(std::move(d)), stream(data->speech) {}

    void append(std::string_view raw) {
        if (seen == raw.size()) return;
        // Pieces can split a Unicode scalar. The stable prefix never shrinks.
        const auto text = asr::oneLine(raw);
        delta.append(text, emitted);
        emitted = text.size();
        seen = raw.size();
    }

    void reset() {
        stream.reset();
        delta.clear();
        seen = emitted = 0;
    }
};

#ifdef ASR_SEGMENT_EXPERIMENT
#include "SegmentRecognizer.h"

const asr::Model& segmentModel(const LSTModel* model) { return model->data->speech; }

LSTRecognizer* openSegmentRecognizer(const LSTModel* model, std::shared_ptr<asr::EncoderSegments> segments) {
    auto* ctx = lst_recognizer_open(model);
    if (!ctx) return nullptr;
    ctx->segments = std::move(segments);
    ctx->stream.use(ctx->segments.get());
    return ctx;
}

#ifdef ASR_STATE_EXPERIMENT
LSTRecognizer* openGroupRecognizer(const LSTModel* model, std::shared_ptr<asr::EncoderGroup> group) {
    auto* ctx = lst_recognizer_open(model);
    if (!ctx) return nullptr;
    ctx->group = std::move(group);
    ctx->stream.use(ctx->group.get());
    return ctx;
}
#endif
#endif

LSTModel* lst_model_open(const char* directory, LSTStatus* status, int* file) {
    LSTStatus result = LST_OK;
    int index = -1;
    LSTModel* model = nullptr;
    if (!directory) {
        result = LST_INVALID_ARGUMENT;
    } else if (!lst_cpu_supported()) {
        result = LST_UNSUPPORTED_CPU;
    } else {
        try {
            model = new LSTModel{load(directory, index)};
        } catch (const asr::DataError& error) {
            result = error.missing ? LST_MISSING_FILE : LST_DAMAGED_FILE;
        } catch (const std::bad_alloc&) {
            result = LST_NO_MEMORY;
            index = -1;
        } catch (...) {
            result = LST_FAILED;
            index = -1;
        }
    }
    if (status) *status = result;
    if (file) *file = index;
    return model;
}

void lst_model_close(LSTModel* model) { delete model; }

LSTDetector* lst_detector_open(const LSTModel* model) {
    if (!model) return nullptr;
    try {
        return new LSTDetector(model->data);
    } catch (...) {
        return nullptr;
    }
}

int lst_detector_push(LSTDetector* ctx, const int16_t* samples, size_t count, float* scores, size_t capacity) {
    if (!ctx || (!samples && count)) return -1;
    const size_t expected = ctx->detector.pending(count);
    if (expected > capacity || (expected && !scores)) return -1;
    try {
        ctx->scores.clear();
        ctx->detector.push({samples, count}, ctx->scores);
        std::copy(ctx->scores.begin(), ctx->scores.end(), scores);
        return int(ctx->scores.size());
    } catch (...) {
        ctx->detector.reset();
        return -1;
    }
}

void lst_detector_close(LSTDetector* ctx) { delete ctx; }

LSTRecognizer* lst_recognizer_open(const LSTModel* model) {
    if (!model) return nullptr;
    try {
        return new LSTRecognizer(model->data);
    } catch (...) {
        return nullptr;
    }
}

const char* lst_recognizer_push(LSTRecognizer* ctx, const int16_t* samples, size_t count) {
    if (!ctx || (!samples && count)) return nullptr;
    try {
        ctx->delta.clear();
        ctx->append(ctx->stream.push({samples, count}));
        return ctx->delta.c_str();
    } catch (...) {
        ctx->reset();
        return nullptr;
    }
}

bool lst_recognizer_needs_boundary(const LSTRecognizer* ctx) { return ctx && ctx->stream.needsBoundary(); }

const char* lst_recognizer_finish(LSTRecognizer* ctx) {
    if (!ctx) return nullptr;
    try {
        ctx->delta.clear();
        ctx->append(ctx->stream.finish());
        ctx->seen = ctx->emitted = 0;
        return ctx->delta.c_str();
    } catch (...) {
        ctx->reset();
        return nullptr;
    }
}

void lst_recognizer_close(LSTRecognizer* ctx) { delete ctx; }

static_assert(int(asr::Kernel::automatic) == LST_KERNEL_AUTO && int(asr::Kernel::neon) == LST_KERNEL_NEON &&
              int(asr::Kernel::dot) == LST_KERNEL_SDOT && int(asr::Kernel::matrix) == LST_KERNEL_I8MM);

bool lst_test_route(LSTKernel kernel, int workers) {
    if (int(kernel) < LST_KERNEL_AUTO || int(kernel) > LST_KERNEL_I8MM) return false;
    const auto choice = static_cast<asr::Kernel>(kernel);
    if (!asr::supports(choice) || (workers != 0 && workers != 1 && workers != 2 && workers != 4)) return false;
    asr::requestedKernel = choice;
    asr::requestedWorkers = workers;
    return true;
}

void lst_profile_start(void) {
    asr::profile.enabled = false;
    asr::profile.clear();
    asr::profile.enabled = true;
}

LSTProfile lst_profile_stop(void) {
    auto& p = asr::profile;
    p.enabled = false;
    const auto ms = [](const std::atomic<uint64_t>& value) { return double(value) / 1e6; };
    const auto stage = [&](asr::Stage s) { return ms(p.stages[size_t(s)]); };
    const int pinned = asr::requestedWorkers;
    return {
        .kernel = static_cast<LSTKernel>(asr::activeKernel()),
        .workers = pinned ? pinned : asr::workerCount(),
        .groups = p.groups,
        .catch_up_groups = p.catchUpGroups,
        .decoder_rows = p.decoderRows,
        .decoder_passes = p.decoderPasses,
        .total = ms(p.total),
        .caller_cpu = ms(p.callerCPU),
        .features = stage(asr::Stage::features),
        .frontend = stage(asr::Stage::frontend),
        .projection = stage(asr::Stage::projection),
        .encoder_attention = stage(asr::Stage::encoderAttention),
        .decoder_projection = stage(asr::Stage::decoderProjection),
        .decoder_attention = stage(asr::Stage::decoderAttention),
        .head = stage(asr::Stage::head),
    };
}
