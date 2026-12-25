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
// The mark is an empty private file with one name.
//
// Refuses
// - an empty or relative path, or one that does not exist,
// - a cache in the data folder, or data or a supplement in LocalSpeechEarlyVoice,
// - LocalSpeechEarlyVoice without a valid mark, unless it is empty,
// - that folder or models if it is a link, of another user, or if others can write,
// - a link or a special file in models.
// It deletes nothing and throws the reason.
//
// The path of cache itself can contain links, such as /var on iOS. The folder must
// belong to the app. This finds mistakes. It does not protect against a program of
// the same user that makes a valid mark or changes the folder at the same time.
std::string cacheFolder(const std::string& cache, const std::string& data, const std::string& supplement);

} // namespace early
