// Tests of cacheFolder with small files in a new folder of its own. Needs no
// models, and never touches anything outside that folder.
//
// usage: early-voice-cache-tests <new folder>
#include "CacheFolder.h"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <sys/stat.h>

namespace fs = std::filesystem;

namespace {

int failures = 0;
void check(bool ok, const char* name) {
    std::printf("%s %s\n", ok ? "ok    " : "FAILED", name);
    failures += !ok;
}
void write(const fs::path& path) {
    fs::create_directories(path.parent_path());
    std::ofstream(path) << "sentinel";
}
bool kept(const fs::path& path) {
    std::ifstream file(path);
    return std::string((std::istreambuf_iterator<char>(file)), {}) == "sentinel";
}
bool refused(const std::string& cache, const fs::path& data, const fs::path& supplement) {
    try {
        early::cacheFolder(cache, data.string(), supplement.string());
        return false;
    } catch (const std::exception& error) {
        return std::string(error.what()).find('/') == std::string::npos; // No path in the reason.
    }
}

} // namespace

int main(int argc, char** argv) {
    std::error_code error;
    if (argc != 2 || !fs::path(argv[1]).is_absolute() || !fs::create_directory(argv[1], error)) {
        std::fprintf(stderr, "usage: %s <absolute path of a folder that does not exist yet>\n", argv[0]);
        return 2;
    }
    const fs::path root = fs::canonical(argv[1]), data = root / "data", supplement = root / "input" / "supplement";
    write(data / "weights");
    write(supplement);
    const auto parent = [&](const char* name) {
        fs::create_directory(root / name);
        return root / name;
    };
    const char* const folder = "LocalSpeechEarlyVoice";

    const auto good = parent("good");
    const fs::path models = early::cacheFolder(good.string(), data.string(), supplement.string());
    check(models == good / folder / "models" && fs::is_empty(models), "makes a new folder");
    write(models / "key" / "file");
    check(early::cacheFolder(good.string(), data.string(), supplement.string()) == models && kept(models / "key" / "file"), "uses its own folder again");
    check(!fs::exists(models / ".local-speech-early-voice-1") && fs::exists(good / folder / ".local-speech-early-voice-1"), "keeps the mark outside");

    const auto empty = parent("empty");
    fs::create_directory(empty / folder);
    fs::permissions(empty / folder, fs::perms::owner_all);
    check(!refused(empty.string(), data, supplement), "accepts an empty folder");

    const auto foreign = parent("foreign");
    write(foreign / folder / "models" / "unrelated");
    check(refused(foreign.string(), data, supplement) && kept(foreign / folder / "models" / "unrelated"), "refuses a folder without the mark");

    check(refused("", data, supplement), "refuses an empty path");
    check(refused("good", data, supplement), "refuses a relative path");
    check(refused((root / "missing").string(), data, supplement) && !fs::exists(root / "missing"), "refuses a missing folder");
    check(refused(supplement.string(), data, supplement) && kept(supplement), "refuses a file");

    const auto shared = parent("shared");
    fs::create_directory(shared / folder);
    fs::permissions(shared / folder, fs::perms::all);
    check(refused(shared.string(), data, supplement), "refuses a folder that others can change");

    const auto target = root / "target";
    write(target / "unrelated");
    const auto linked = parent("linked");
    fs::create_directory_symlink(target, linked / folder);
    check(refused(linked.string(), data, supplement) && kept(target / "unrelated"), "refuses a link as its folder");

    const auto inner = parent("inner");
    early::cacheFolder(inner.string(), data.string(), supplement.string());
    fs::remove(inner / folder / "models");
    fs::create_directory_symlink(target, inner / folder / "models");
    check(refused(inner.string(), data, supplement) && kept(target / "unrelated"), "refuses a link as its models");

    const auto deep = parent("deep");
    const fs::path deepModels = early::cacheFolder(deep.string(), data.string(), supplement.string());
    fs::create_directory_symlink(target, deepModels / "key");
    check(refused(deep.string(), data, supplement) && kept(target / "unrelated"), "refuses a link in its models");

    // A file with the name of the mark that this library did not make. The models
    // beside it must stay.
    const auto marked = [&](const char* name, const char* test, auto make) {
        const auto cache = parent(name), own = cache / folder;
        write(own / "models" / "unrelated");
        make(own / ".local-speech-early-voice-1");
        check(refused(cache.string(), data, supplement) && kept(own / "models" / "unrelated"), test);
    };
    const auto emptyFile = [](const fs::path& path, fs::perms mode) {
        std::ofstream(path).close();
        fs::permissions(path, mode);
    };
    const auto owner = fs::perms::owner_read | fs::perms::owner_write;
    marked("full", "refuses a mark with content", [&](const fs::path& mark) {
        write(mark);
        fs::permissions(mark, owner);
    });
    marked("open", "refuses a mark that others can read", [&](const fs::path& mark) { emptyFile(mark, owner | fs::perms::group_read); });
    marked("directory", "refuses a folder as the mark", [&](const fs::path& mark) { fs::create_directory(mark); });
    emptyFile(root / "empty-file", owner);
    marked("symbolic", "refuses a link as the mark", [&](const fs::path& mark) { fs::create_symlink(root / "empty-file", mark); });
    marked("hard", "refuses a second name of an empty file", [&](const fs::path& mark) { fs::create_hard_link(root / "empty-file", mark); });
    fs::permissions(target / "unrelated", owner);
    marked("hard-full", "refuses a second name of another file", [&](const fs::path& mark) { fs::create_hard_link(target / "unrelated", mark); });
    check(kept(target / "unrelated") && fs::exists(root / "empty-file"), "keeps the files behind the names");

    check(refused(data.string(), data, supplement) && !fs::exists(data / folder), "refuses the data folder");
    fs::create_directory(data / "sub");
    check(refused((data / "sub").string(), data, supplement) && fs::is_empty(data / "sub"), "refuses a folder in the data");
    write(good / folder / "data" / "weights");
    check(refused(good.string(), good / folder / "data", supplement) && kept(good / folder / "data" / "weights"), "refuses data in the cache");
    write(models / "supplement");
    check(refused(good.string(), data, models / "supplement") && kept(models / "supplement"), "refuses a supplement in the cache");

    check(kept(data / "weights") && kept(supplement), "keeps the input");
    std::printf("%s\n", failures ? "FAILED" : "PASSED");
    return failures ? 1 : 0;
}
