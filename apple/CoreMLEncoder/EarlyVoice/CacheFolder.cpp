#include "CacheFolder.h"

#include <cerrno>
#include <fcntl.h>
#include <filesystem>
#include <stdexcept>
#include <sys/stat.h>
#include <unistd.h>

namespace early {

namespace fs = std::filesystem;

namespace {

constexpr auto kFolder = "LocalSpeechEarlyVoice";
constexpr auto kMark = ".local-speech-early-voice-1";

void require(bool ok, const char* reason) {
    if (!ok) throw std::runtime_error(reason);
}

// Without links, so that parent_path is the real parent.
fs::path existing(const std::string& path, const char* reason) {
    require(!path.empty() && path.find('\0') == std::string::npos && fs::path(path).is_absolute(), reason);
    std::error_code error;
    auto result = fs::canonical(path, error);
    require(!error, reason);
    return result;
}

// By identity, because names can differ in case.
bool isInside(fs::path path, const fs::path& folder) {
    while (true) {
        std::error_code error;
        const bool same = fs::equivalent(path, folder, error);
        require(!error, "cannot compare the cache with the input");
        if (same) return true;
        if (!path.has_relative_path()) return false;
        path = path.parent_path();
    }
}

// Makes the folder if there is nothing. Never follows a link.
void ownFolder(const fs::path& path) {
    if (mkdir(path.c_str(), 0700) != 0) require(errno == EEXIST, "cannot create the model cache");
    struct stat info {};
    require(lstat(path.c_str(), &info) == 0 && S_ISDIR(info.st_mode), "the model cache is not a folder");
    require(info.st_uid == geteuid() && !(info.st_mode & 022), "the model cache is not private");
}

bool hasMark(const fs::path& mark) {
    struct stat info {};
    if (lstat(mark.c_str(), &info) != 0) {
        require(errno == ENOENT, "cannot read the mark of the model cache");
        return false;
    }
    // Anything else with this name belongs to something else.
    require(S_ISREG(info.st_mode) && info.st_uid == geteuid() && info.st_size == 0 && info.st_nlink == 1 && !(info.st_mode & 077),
            "the mark of the model cache is not valid");
    return true;
}

} // namespace

std::string cacheFolder(const std::string& cache, const std::string& data, const std::string& supplement) {
    const auto parent = existing(cache, "the cache is not an absolute path of an existing folder");
    const auto input = existing(data, "the data folder is not an absolute path of an existing folder");
    const auto file = existing(supplement, "the supplement is not an absolute path of an existing file");
    std::error_code error;
    require(fs::is_directory(parent, error) && fs::is_directory(input, error), "the cache and the data must be folders");
    require(fs::is_regular_file(file, error), "the supplement is not a file");
    require(!isInside(parent, input), "the cache is in the data folder"); // Before anything is made.

    const auto folder = parent / kFolder, mark = folder / kMark, models = folder / "models";
    ownFolder(folder);
    require(!isInside(input, folder) && !isInside(file, folder), "the cache contains the input");
    if (!hasMark(mark)) {
        // An empty one can be left from a process that ended right here.
        require(fs::is_empty(folder, error) && !error, "the folder for the model cache belongs to something else");
        const int made = open(mark.c_str(), O_CREAT | O_EXCL | O_NOFOLLOW | O_WRONLY | O_CLOEXEC, 0600);
        require(made >= 0, "cannot mark the model cache");
        close(made);
    }
    ownFolder(models);
    // Links that something else left could lead out of the cache later.
    for (auto it = fs::recursive_directory_iterator(models, error); !error && it != fs::recursive_directory_iterator(); it.increment(error)) {
        const auto status = it->symlink_status(error);
        if (error) break;
        require(fs::is_directory(status) || fs::is_regular_file(status), "the model cache contains a link or a special file");
    }
    require(!error, "cannot read the model cache");
    return models.string();
}

} // namespace early
