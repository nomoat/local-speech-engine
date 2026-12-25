#pragma once
#include "CoreMLSegments.h"
#include "LocalSpeechTrial.h"

#import <Foundation/Foundation.h>

#include <functional>
#include <memory>
#include <string>
#include <vector>

// The measurement that the command line tool and the iOS lab app share: one
// segmentation, one set of clocks and one report format. Foundation only.

using Samples = std::vector<int16_t>;
using ModelHandle = std::unique_ptr<LSTModel, decltype(&lst_model_close)>;
using RecognizerHandle = std::unique_ptr<LSTRecognizer, decltype(&lst_recognizer_close)>;

// Another Core ML encoder to measure. load runs in the timed "load" phase, and
// open then makes a recognizer that uses it.
struct CustomEngine {
    std::function<std::shared_ptr<CoreMLEngine>(const LSTModel*, const Step&)> load;
    std::function<LSTRecognizer*(const LSTModel*)> open;
};

struct BenchmarkOptions {
    std::string data;
    // "native" is the product engine. "segments" is the same engine called
    // through the segment interface. "cpu", "ane", "all" and "gpu" are the Core
    // ML compute units that are allowed. They do not prove where work ran.
    std::string route;
    std::string compiled; // Core ML routes only.
    bool realtime = true;
    int passes = 1;
    // Phases: "open", "load", "warm-up" and "measure". Called for every 32 ms
    // of audio, so it must be fast. A throw ends the run, which then reports
    // complete = false.
    Step step;
    // If set, replaces the engine of the route, which is then only a name.
    CustomEngine custom{};
};

// Runs one route and always returns a report. Only a report with complete =
// true has results. A failure keeps the earlier passes for diagnosis, the
// reason in "error" and the phase in "failedPhase". There is no fallback.
NSDictionary* runBenchmark(const BenchmarkOptions& options, const Samples& pcm);

Samples readPCM(const std::string& path); // Headerless 16 kHz mono PCM16.
double parseSeconds(const std::string& text); // Refuses anything but one finite number.
Units parseUnits(const std::string& name);
ModelHandle openModel(const std::string& folder);
std::vector<std::string> dataSources(); // The files compiled into the library, as "name:sha256".

NSDictionary* summary(const std::vector<float>& values); // count, p50, p95 and max.
double processCPUMs(); // User and system time of this process only.
// The "Peak" value covers the whole life of the process, not one run.
NSDictionary* processMemory();
