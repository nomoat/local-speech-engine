#include "streaming.h"
#include "text.h"

#include <mach-o/dyld.h>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string_view>

namespace fs = std::filesystem;
namespace {

#ifdef VOXT_LOCAL
asr::Model::ShardDirectory modelDirectory() {
#else
fs::path modelDirectory() {
    if (auto* model = std::getenv("ASR_MODEL"); model && *model) return model;
    if (auto* root = std::getenv("ASR_ASSETS"); root && *root)
        return fs::path(root) / "model";
#endif
    uint32_t n = 0;
    _NSGetExecutablePath(nullptr, &n);
    std::vector<char> name(n);
    if (_NSGetExecutablePath(name.data(), &n)) throw std::runtime_error("cannot locate executable");
    const auto root = fs::canonical(name.data()).parent_path().parent_path();
#ifdef VOXT_LOCAL
    return {root / "Resources/cpu"};
#else
    return root / "assets/model";
#endif
}

std::vector<int16_t> readPCM(const fs::path& file) {
    static_assert(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__);
    std::ifstream stream(file, std::ios::binary | std::ios::ate);
    if (!stream) throw std::runtime_error("cannot open input: " + file.string());
    std::streamoff size = stream.tellg();
    if (size < 2 * asr::kRate / 10 || size > 2 * asr::kRate * 60 || size % 2)
        throw std::runtime_error("expected 0.1 to 60 s of 16 kHz mono signed 16-bit PCM");
    std::vector<int16_t> audio(size / 2);
    auto* data = reinterpret_cast<char*>(audio.data());
    if (!stream.seekg(0).read(data, size)) throw std::runtime_error("cannot read input");
    std::string_view header(data, 12);
    if ((header.starts_with("RIFF") && header.ends_with("WAVE")) ||
        (header.starts_with("FORM") && (header.ends_with("AIFF") || header.ends_with("AIFC"))))
        throw std::runtime_error("expected headerless PCM");
    return audio;
}

// Private, anonymous pipes. A little-endian byte count precedes each PCM
// request and UTF-8 reply. An empty request drains just the current tail.
void runStream(const asr::Model& model) {
    asr::Stream stream(model);
    std::vector<int16_t> audio;
    for (;;) {
        uint32_t bytes;
        if (!std::cin.read(reinterpret_cast<char*>(&bytes), sizeof(bytes))) {
            if (std::cin.eof() && !std::cin.gcount()) return;
            throw std::runtime_error("truncated request");
        }
        if (bytes % 2 || bytes > 2 * asr::kRate * 20)
            throw std::runtime_error("invalid audio block size");
        audio.resize(bytes / 2);
        if (bytes && !std::cin.read(reinterpret_cast<char*>(audio.data()), bytes))
            throw std::runtime_error("truncated PCM block");
        auto response = bytes ? asr::oneLine(stream.push(audio)) : asr::oneLine(stream.finish());
        uint32_t size = uint32_t(response.size());
        std::cout.write(reinterpret_cast<const char*>(&size), sizeof(size));
        std::cout.write(response.data(), size).flush();
        if (!std::cout) return;
    }
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::cerr << "usage: asr-engine <input.pcm> | --stream\n";
        return 2;
    }
    try {
        if (std::string_view(argv[1]) == "--stream") {
            std::ios::sync_with_stdio(false);
            std::cin.tie(nullptr);
            runStream(asr::Model(modelDirectory()));
            return 0;
        }
        auto samples = readPCM(argv[1]);
        asr::Model model(modelDirectory());
        std::cout << asr::oneLine(asr::transcribe(model, samples)) << '\n';
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "asr-engine: " << e.what() << '\n';
        return 1;
    }
}
