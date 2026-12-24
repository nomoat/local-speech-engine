#pragma once
#import <Foundation/Foundation.h>

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <sys/stat.h>

// A folder that appears under its final name only when it is complete. Work
// happens in "<name>.partial-XXXXXX" next to it, which a failure removes. If
// the process is killed, that folder stays and the owner can delete it.
class StagedFolder {
    std::string target, staging;
    bool done = false;

    static std::runtime_error failure(const std::string& what) { return std::runtime_error(what + ": " + strerror(errno)); }

public:
    explicit StagedFolder(std::string output) : target(std::move(output)) {
        while (target.size() > 1 && target.back() == '/') target.pop_back();
        struct stat info;
        if (target.empty() || lstat(target.c_str(), &info) == 0) throw std::runtime_error("the output folder already exists");
        NSString* parent = @(target.c_str()).stringByDeletingLastPathComponent;
        NSError* error = nil;
        if (parent.length && ![NSFileManager.defaultManager createDirectoryAtPath:parent withIntermediateDirectories:YES attributes:nil error:&error])
            throw std::runtime_error("cannot create the parent folder");
        std::string name = target + ".partial-XXXXXX";
        if (!mkdtemp(name.data())) throw failure("cannot create a temporary folder");
        staging = name;
    }
    ~StagedFolder() {
        if (!done) [NSFileManager.defaultManager removeItemAtPath:@(staging.c_str()) error:nil];
    }
    StagedFolder(const StagedFolder&) = delete;
    StagedFolder& operator=(const StagedFolder&) = delete;

    const std::string& path() const { return staging; }

    // Fails, and changes nothing, if the final name was taken in the meantime.
    void commit() {
        if (renamex_np(staging.c_str(), target.c_str(), RENAME_EXCL) != 0) throw failure("cannot publish the output folder");
        done = true;
    }
};
