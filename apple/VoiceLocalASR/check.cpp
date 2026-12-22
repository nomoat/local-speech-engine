#include "VoiceLocalASR.h"
#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

std::string read(const fs::path& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) throw std::runtime_error("missing test input");
    return {std::istreambuf_iterator<char>(file), {}};
}

void require(bool result, const char* reason) {
    if (!result) throw std::runtime_error(reason);
}

int main(int argc, char** argv) {
    require(argc == 3, "usage: check <weights> <sample-folder>");
    require(!voiceasr_open(nullptr) && !voiceasr_open(argv[2]), "invalid model accepted");
    std::unique_ptr<VoiceASR, decltype(&voiceasr_close)> engine(voiceasr_open(argv[1]), voiceasr_close);
    auto* ctx = engine.get();
    require(ctx, "open failed");
    require(!voiceasr_push(ctx, "x", 1) && !voiceasr_push(ctx, nullptr, 2), "invalid PCM accepted");
    require(std::string(voiceasr_finish(ctx)).empty(), "empty utterance emitted text");
    const auto start = std::chrono::steady_clock::now();
    double audio = 0;
    for (int n = 1; n <= 3; ++n) {
        const auto stem = fs::path(argv[2]) / ("public_0" + std::to_string(n));
        auto pcm = read(stem.string() + ".pcm");
        auto expected = read(stem.string() + ".expected.txt");
        while (!expected.empty() && expected.back() == '\n') expected.pop_back();
        voiceasr_push(ctx, pcm.data(), 1024);
        voiceasr_cancel(ctx);
        require(std::string(voiceasr_finish(ctx)).empty(), "cancel leaked text");
        std::string text;
        int updates = 0;
        for (size_t offset = 0; offset < pcm.size(); offset += 1234) {
            const auto* delta = voiceasr_push(ctx, pcm.data() + offset, std::min<size_t>(1234, pcm.size() - offset));
            require(delta, "push failed");
            if (*delta) ++updates;
            text += delta;
            require(expected.starts_with(text), "incorrect partial result");
        }
        require(updates >= 3, "no interim results");
        text += voiceasr_finish(ctx);
        require(text == expected, "wrong final result");
        require(std::string(voiceasr_finish(ctx)).empty(), "duplicate final text");
        audio += double(pcm.size()) / 32000;
    }
    const auto elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    require(voiceasr_workers() != 0, "CPU tuning incomplete");
#ifdef VOICEASR_TEST_BASELINE
    require(!voiceasr_has_dot_product(), "baseline dispatch ignored");
#endif
    std::cout << "3/3 clips matched, SDOT " << voiceasr_has_dot_product() << ", workers "
              << voiceasr_workers() << ", RTF including tail " << elapsed / audio << '\n';
}
