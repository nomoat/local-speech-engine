#pragma once
#include "Step.h"

#include <cstdint>
#include <string>

constexpr int64_t kMaxSupplementBytes = 5 << 20; // pack.py has the same limit.

// What a supplement rebuilds. Each has its own magic, and one is never taken for
// the other.
enum class SupplementKind {
    segments, // pack.py, 25 packages for compileSegments.
    state,    // State/pack_state.py, one package for compileState.
};

struct RestoreReport {
    int64_t supplementBytes = 0; // The extra download.
    int64_t restoredBytes = 0;   // Written to the output.
    int64_t reusedBytes = 0;     // Of these, made from the eight data files.
    int files = 0, matrices = 0;
    double verifyMs = 0, assembleMs = 0, writeMs = 0;
};

// Checks the size and the digest of a supplement without using it. Throws the
// reason. restorePackages does this too, so it is only for models that were
// restored earlier.
void verifySupplement(const std::string& supplement, const std::string& expectedSHA256);

// Rebuilds the exported .mlpackage folders, byte for byte, from the eight
// installed data files and a supplement of the given kind. Public API only, the same code on macOS and iOS.
//
// expectedSHA256 is the digest of the whole supplement. It must come from a
// source the app already trusts, such as a constant in the signed app. The
// digests inside the supplement only detect damage and prove no origin.
//
// The output must not exist. It appears only when every file is complete and
// has the expected digest. Needs memory for the supplement and one matrix, not
// for a whole file. Blocks the caller, and refuses the main thread on iOS. Throws the reason.
RestoreReport restorePackages(const std::string& data, const std::string& supplement,
                              const std::string& expectedSHA256, const std::string& output,
                              const Step& step = {}, SupplementKind kind = SupplementKind::segments);
