// Host check of the SDK against vad/infer.py, the public transcripts and
// damaged data. Never prints model content.
#include "LocalSpeechTrial.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using Samples = std::vector<int16_t>;
using Model = std::unique_ptr<LSTModel, decltype(&lst_model_close)>;
using Detector = std::unique_ptr<LSTDetector, decltype(&lst_detector_close)>;
using Recognizer = std::unique_ptr<LSTRecognizer, decltype(&lst_recognizer_close)>;

std::string read(const fs::path& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) throw std::runtime_error("missing test input " + path.filename().string());
    return {std::istreambuf_iterator<char>(file), {}};
}

template <typename T> std::vector<T> values(const fs::path& path) {
    const auto bytes = read(path);
    std::vector<T> result(bytes.size() / sizeof(T));
    std::copy_n(bytes.data(), result.size() * sizeof(T), reinterpret_cast<char*>(result.data()));
    return result;
}

void require(bool result, const std::string& reason) {
    if (!result) throw std::runtime_error(reason);
}

Model open(const fs::path& folder) {
    LSTStatus status;
    int file;
    Model model(lst_model_open(folder.c_str(), &status, &file), lst_model_close);
    require(model && status == LST_OK && file == -1, "open failed");
    return model;
}

std::vector<float> detect(const LSTModel* model, const Samples& pcm, size_t chunk) {
    Detector detector(lst_detector_open(model), lst_detector_close);
    require(bool(detector), "detector failed");
    std::vector<float> scores, buffer(chunk / 160 + 2);
    for (size_t offset = 0; offset < pcm.size(); offset += chunk) {
        const auto count = std::min(chunk, pcm.size() - offset);
        const int n = lst_detector_push(detector.get(), pcm.data() + offset, count, buffer.data(), buffer.size());
        require(n >= 0, "detector push failed");
        scores.insert(scores.end(), buffer.begin(), buffer.begin() + n);
    }
    return scores;
}

// The main window of tools/vad_v4_scores.py.
std::string events(const std::vector<float>& scores) {
    std::string result;
    std::deque<bool> flags;
    bool active = false;
    int matches = 0;
    for (size_t i = 0; i < scores.size(); ++i) {
        const size_t length = active ? 208 : 48;
        const int needed = active ? 193 : 24;
        const bool match = (scores[i] >= .5f) != active;
        flags.push_back(match);
        matches += match;
        if (flags.size() > length) {
            matches -= flags.front();
            flags.pop_front();
        }
        if (flags.size() < length || matches < needed) continue;
        active = !active;
        flags.clear();
        matches = 0;
        result += (active ? "begin " : "end ") + std::to_string(i + 1) + "\n";
    }
    return result;
}

std::string transcribe(LSTRecognizer* ctx, const Samples& pcm, size_t chunk, int& updates) {
    std::string text;
    for (size_t offset = 0; offset < pcm.size(); offset += chunk) {
        const char* delta = lst_recognizer_push(ctx, pcm.data() + offset, std::min(chunk, pcm.size() - offset));
        require(delta, "push failed");
        if (*delta) ++updates;
        text += delta;
    }
    const char* tail = lst_recognizer_finish(ctx);
    require(tail, "finish failed");
    return text + tail;
}

void damage(const fs::path& data, const fs::path& scratch) {
    // Link the large files and replace one small file at a time.
    for (int target = 0; target < lst_file_count(); ++target) {
        const std::string name = lst_file(target)->name;
        if (name.ends_with(".static")) continue;
        const auto original = read(data / name);
        for (const std::string kind : {"missing", "short", "flipped"}) {
            fs::remove_all(scratch);
            fs::create_directories(scratch);
            for (int i = 0; i < lst_file_count(); ++i) {
                if (i != target) fs::create_symlink(fs::canonical(data / lst_file(i)->name), scratch / lst_file(i)->name);
            }
            if (kind != "missing") {
                auto bytes = original;
                if (kind == "short") bytes.pop_back();
                else bytes[bytes.size() / 2] ^= 1;
                std::ofstream(scratch / name, std::ios::binary) << bytes;
            }
            LSTStatus status;
            int file;
            Model model(lst_model_open(scratch.c_str(), &status, &file), lst_model_close);
            require(!model && file == target, name + " " + kind + " accepted");
            require(status == (kind == "missing" ? LST_MISSING_FILE : LST_DAMAGED_FILE), "wrong status for " + kind);
        }
    }
    fs::remove_all(scratch);
}

int main(int argc, char** argv) try {
    require(argc == 5, "usage: check <data> <oracle> <samples> <scratch>");
    const fs::path data = argv[1], oracle = argv[2], samples = argv[3];
    require(lst_cpu_supported() && !lst_file(-1) && !lst_file(lst_file_count()), "manifest bounds");
    require(!lst_model_open(nullptr, nullptr, nullptr), "null directory accepted");
    damage(data, argv[4]);

    auto model = open(data);
    double worst = 0;
    int compared = 0;
    std::ifstream names(oracle / "cases.txt");
    for (std::string name; std::getline(names, name);) {
        const auto pcm = values<int16_t>(oracle / (name + ".pcm"));
        const auto expected = values<float>(oracle / (name + ".scores"));
        for (size_t chunk : {size_t(1), size_t(159), size_t(317), size_t(512), pcm.size()}) {
            if (chunk == 1 && name != "public1") continue;
            const auto actual = detect(model.get(), pcm, chunk);
            require(actual.size() == expected.size(), name + " score count");
            for (size_t i = 0; i < actual.size(); ++i)
                worst = std::max(worst, double(std::abs(actual[i] - expected[i])));
            require(events(actual) == read(oracle / (name + ".events")), name + " events");
        }
        ++compared;
    }
    require(compared == 11, "incomplete oracle");
    std::cout << "VAD: " << compared << " inputs, largest difference " << worst << '\n';
    require(worst <= 1e-4, "VAD differs from vad/infer.py");

    Detector detector(lst_detector_open(model.get()), lst_detector_close);
    const Samples one(320);
    float score;
    require(lst_detector_push(detector.get(), one.data(), 320, &score, 0) == -1, "short buffer accepted");
    require(lst_detector_push(detector.get(), one.data(), 320, &score, 1) == 1, "rejected call consumed audio");

    // Close and map again. The vocabulary must follow the model.
    for (int round = 0; round < 2; ++round) {
        Recognizer recognizer(lst_recognizer_open(model.get()), lst_recognizer_close);
        require(bool(recognizer), "recognizer failed");
        model.reset();
        auto* ctx = recognizer.get();
        require(std::string(lst_recognizer_finish(ctx)).empty(), "empty utterance emitted text");
        const auto start = std::chrono::steady_clock::now();
        double audio = 0;
        for (int n = 1; n <= 3; ++n) {
            const auto stem = samples / ("public_0" + std::to_string(n));
            const auto pcm = values<int16_t>(stem.string() + ".pcm");
            auto expected = read(stem.string() + ".expected.txt");
            while (!expected.empty() && expected.back() == '\n') expected.pop_back();
            int updates = 0;
            require(transcribe(ctx, pcm, 617, updates) == expected, "wrong text for sample " + std::to_string(n));
            require(updates >= 3, "no interim results");
            require(std::string(lst_recognizer_finish(ctx)).empty(), "duplicate final text");
            audio += double(pcm.size()) / 16000;
        }
        const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
        std::cout << "ASR round " << round + 1 << ": 3 samples matched, real-time factor " << elapsed.count() / audio << '\n';
        recognizer.reset();
        model = open(data);
    }

    // Every kernel and thread count must give the same interim and final text.
    require(!lst_test_route(LST_KERNEL_AUTO, 3) && !lst_test_route(LSTKernel(9), 0), "invalid route accepted");
    std::vector<std::string> reference;
    int routes = 0;
    for (int kernel = LST_KERNEL_NEON; kernel <= LST_KERNEL_I8MM; ++kernel) {
        for (int workers : {1, 2, 4, 0}) {
            if (!lst_test_route(LSTKernel(kernel), workers)) continue;
            Recognizer recognizer(lst_recognizer_open(model.get()), lst_recognizer_close);
            require(bool(recognizer), "recognizer failed");
            std::vector<std::string> outputs;
            lst_profile_start();
            for (int n = 1; n <= 3; ++n) {
                const auto pcm = values<int16_t>(samples / ("public_0" + std::to_string(n) + ".pcm"));
                for (size_t offset = 0; offset < pcm.size(); offset += 512) {
                    const char* delta = lst_recognizer_push(recognizer.get(), pcm.data() + offset, std::min(size_t(512), pcm.size() - offset));
                    require(delta, "route push failed");
                    outputs.emplace_back(delta);
                }
                const char* tail = lst_recognizer_finish(recognizer.get());
                require(tail, "route finish failed");
                outputs.emplace_back(tail);
            }
            const auto profile = lst_profile_stop();
            require(profile.kernel == kernel && profile.groups > 0, "wrong route profile");
            require(workers == 0 || profile.workers == workers, "wrong thread count");
            require(profile.decoder_passes < profile.decoder_rows, "blank inputs were not combined");
            if (reference.empty()) reference = outputs;
            require(outputs == reference, "routes give different text");
            std::cout << "Route kernel " << kernel << ", workers " << workers << ": " << profile.total / double(profile.groups)
                      << " ms per group (frontend " << profile.frontend << ", projection " << profile.projection
                      << ", attention " << profile.encoder_attention << ", decoder " << profile.decoder_projection << " + "
                      << profile.decoder_attention << ", head " << profile.head << " ms in total)\n";
            ++routes;
        }
    }
    require(routes >= 4 && lst_test_route(LST_KERNEL_AUTO, 0), "no route available");

    // The library never cuts by itself, and reports when the caller must.
    Recognizer recognizer(lst_recognizer_open(model.get()), lst_recognizer_close);
    const Samples second(16000);
    for (int i = 0; i < 48; ++i) {
        if (lst_recognizer_needs_boundary(recognizer.get())) break;
        require(lst_recognizer_push(recognizer.get(), second.data(), second.size()), "long utterance failed");
    }
    require(lst_recognizer_finish(recognizer.get()), "long finish failed");
    std::cout << "LocalSpeechTrial check passed\n";
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
