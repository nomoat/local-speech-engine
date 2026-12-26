#pragma once

#include "engine.h"
#include <cstring>

namespace asr {

std::shared_ptr<const uint8_t> desktopShard(const std::filesystem::path& folder, size_t index);

// The streaming executable and the Mac app share the same verified data
// layout. The app ships without model files and reads them after installation.
inline Model::Data desktopData(const std::filesystem::path& root) {
    Model::Data data{};
    for (size_t i = 0; i < data.shards.size(); ++i) {
        data.shards[i] = desktopShard(root / "cpu", i);
    }
    auto parameters = mapVerified(root / "common/parameters.bin", sizeof(Parameters),
        "5e062a0ec0cf900cfaef2b94e0a2668f1b231f123b564b0e567b9d6ca33490e6");
    std::memcpy(&data.parameters, parameters.get(), sizeof(data.parameters));
    data.vocabularyBytes = 520327;
    data.vocabulary = mapVerified(root / "common/vocab.bin", data.vocabularyBytes,
        "61aef701c9871ef5605362943f3d4a73b2a4409cd280086b1a7999cf974baf53");
    return data;
}

}  // namespace asr
