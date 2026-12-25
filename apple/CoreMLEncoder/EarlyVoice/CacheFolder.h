#pragma once
#include <string>

namespace early {

// Finds or makes the folder for the compiled models:
//
//     <cache>/LocalSpeechEarlyVoice/.local-speech-early-voice-1   the mark
//     <cache>/LocalSpeechEarlyVoice/models                        the result
//
// The code that fills the result deletes everything else in it. So this accepts
// only a folder with the mark, or makes one, and the mark is outside the result.
// Refuses an empty or relative path, a folder without the mark that is not empty,
// one of another user or that others can change, links, and a cache that contains
// the data or the supplement or lies in the data folder. It deletes nothing.
// Throws the reason. All arguments are absolute paths that exist.
std::string cacheFolder(const std::string& cache, const std::string& data, const std::string& supplement);

} // namespace early
