// Runs a recording through Impo's real pipeline, with its voice detection and
// queues, while the ANE encoder is prepared, revoked or fails. Mac only.
import Foundation
import LocalSpeechEarlyTest
import LocalSpeechTrial

private let usage = """
usage: early-voice <data folder> <pcm> [options] > report.json

  --supplement <file> --sha256 <digest> --cache <folder>   for the ANE encoder
  --ready                prepare it first, and start the audio when it is ready
  --ready-timeout <s>    give up after this time, 300 without the option
  --prepare-at <s>       start the preparation at this second of the audio
  --revoke-at <s>        the app leaves the foreground
  --allow-at <s>         the app returns
  --unload-at <s>        memory pressure
  --throw-at <s>         the next prediction fails
  --stall-at <s>         the next prediction does not return in time
  --fast                 do not wait for real time
  --text <new file>      write every text update, one JSON object in each line.
                         Without it, no text is kept.

The audio is headerless 16 kHz mono PCM16. A control can be given more than once.
Its time is the audio that was queued, not what the encoder has reached.
"""

private func stop(_ message: String) -> Never {
    FileHandle.standardError.write(Data((message + "\n").utf8))
    exit(2)
}

private func uptime() -> Double { ProcessInfo.processInfo.systemUptime }

/// User and system time of all threads of this process, without system services.
private func processCPU() -> Double {
    var usage = rusage()
    guard getrusage(RUSAGE_SELF, &usage) == 0 else { stop("cannot read the CPU time") }
    let seconds = { (time: timeval) in Double(time.tv_sec) + Double(time.tv_usec) / 1_000_000 }
    return seconds(usage.ru_utime) + seconds(usage.ru_stime)
}

/// Makes a new private file. Never replaces one, and never follows a link.
private func newFile(_ path: String) -> FileHandle {
    let descriptor = open(path, O_CREAT | O_EXCL | O_NOFOLLOW | O_WRONLY | O_CLOEXEC, 0o600)
    guard descriptor >= 0 else { stop("cannot create the text file: \(String(cString: strerror(errno)))") }
    return FileHandle(fileDescriptor: descriptor, closeOnDealloc: true)
}

private struct Options {
    enum Action: String { case prepare, revoke, allow, unload, fail = "throw", stall }
    var data = URL(filePath: "/"), audio = URL(filePath: "/")
    var supplement: String?, cache: String?, sha256 = "" // As given: the library checks them.
    var text: String?
    var ready = false, fast = false, readyTimeout = 300.0
    var actions: [(at: Double, action: Action)] = []

    init(_ arguments: [String]) {
        guard arguments.count >= 2 else { stop(usage) }
        data = URL(filePath: arguments[0]); audio = URL(filePath: arguments[1])
        var rest = arguments.dropFirst(2)
        while let name = rest.popFirst() {
            if name == "--ready" { ready = true; continue }
            if name == "--fast" { fast = true; continue }
            guard let value = rest.popFirst() else { stop(usage) }
            switch name {
            case "--supplement": supplement = value
            case "--cache": cache = value
            case "--sha256": sha256 = value
            case "--text": text = value
            case "--ready-timeout":
                guard let seconds = Double(value), seconds.isFinite, seconds > 0 else { stop(usage) }
                readyTimeout = seconds
            default:
                guard name.hasPrefix("--"), name.hasSuffix("-at"), let action = Action(rawValue: String(name.dropFirst(2).dropLast(3))),
                      let at = Double(value), at.isFinite, at >= 0 else { stop(usage) }
                actions.append((at, action))
            }
        }
        actions.sort { $0.at < $1.at }
        if ready || actions.contains(where: { $0.action == .prepare }), supplement == nil || cache == nil || sha256.isEmpty { stop(usage) }
    }
}

/// What the pipeline reports. Called on its queues. Elapsed times are real time
/// since the audio started. Samples are positions in the audio.
private final class Recorder: @unchecked Sendable {
    struct Segment {
        var beginSample = 0, onsetSample = 0
        var endSample: Int?
        var beganElapsed = 0.0
        var endedElapsed: Double?, firstTextElapsed: Double?, settledElapsed: Double?
        var end = "", outcome = "open"
        var updates = 0, scalars = 0
    }
    /// The pipeline turns samples into dates from here, and this turns them back.
    static let clock = Date(timeIntervalSinceReferenceDate: 0)

    private let lock = NSLock()
    private let start: Double
    private let keepsText: Bool
    private var segments: [Int: Segment] = [:]
    private var texts: [(segment: Int, text: String)] = []
    private var longestWait = 0.0, overloaded = false, detectorFailed = false
    private var load = LocalSpeechPipeline.Load()

    init(start: Double, keepsText: Bool) { self.start = start; self.keepsText = keepsText }

    private static func sample(_ date: Date) -> Int {
        Int((date.timeIntervalSince(clock) * LocalSpeechPipeline.sampleRate).rounded())
    }

    func receive(_ update: LocalSpeechPipeline.Update) {
        let now = uptime() - start
        lock.withLock {
            switch update {
            case .began(let id, let startedAt, let onset, _):
                segments[id] = Segment(beginSample: Self.sample(startedAt), onsetSample: Self.sample(onset), beganElapsed: now)
            case .words(let id, let text):
                segments[id]?.updates += 1
                segments[id]?.scalars += text.unicodeScalars.count
                if segments[id]?.firstTextElapsed == nil { segments[id]?.firstTextElapsed = now }
                if keepsText { texts.append((id, text)) }
            case .ended(let id, let date, let reason):
                segments[id]?.endSample = Self.sample(date)
                segments[id]?.endedElapsed = now
                segments[id]?.end = reason.rawValue
            case .settled(let id):
                segments[id]?.settledElapsed = now
                segments[id]?.outcome = "settled"
            case .failed(let id):
                segments[id]?.settledElapsed = now
                segments[id]?.outcome = "failed"
            case .level(_, _, let load):
                self.load = load
                longestWait = max(longestWait, load.waiting)
            case .overloaded: overloaded = true
            case .detectorFailed: detectorFailed = true
            }
        }
    }

    /// Without times, so that two runs can be compared line by line.
    func writeTexts(to file: FileHandle) throws {
        for (segment, text) in lock.withLock({ texts }) {
            var line = try JSONSerialization.data(withJSONObject: ["segment": segment, "text": text] as [String: Any], options: .sortedKeys)
            line.append(10)
            try file.write(contentsOf: line)
        }
    }

    var report: [String: Any] {
        lock.withLock {
            ["heardSeconds": load.heard, "recognizedSeconds": load.recognized, "computeSeconds": load.compute,
             "longestWaitSeconds": longestWait, "overloaded": overloaded, "detectorFailed": detectorFailed,
             "segments": segments.sorted { $0.key < $1.key }.map { id, segment -> [String: Any] in
                 var values: [String: Any] = ["id": id, "beginSample": segment.beginSample, "onsetSample": segment.onsetSample,
                                              "beganElapsed": segment.beganElapsed, "end": segment.end, "outcome": segment.outcome,
                                              "textUpdates": segment.updates, "textScalars": segment.scalars]
                 values["endSample"] = segment.endSample
                 values["endedElapsed"] = segment.endedElapsed
                 values["firstTextElapsed"] = segment.firstTextElapsed
                 values["settledElapsed"] = segment.settledElapsed
                 return values
             }]
        }
    }
}

@main
private struct Exercise {
    static let block = 512 // 32 ms, as in the lab app and the command line tools.
    static let blocksBetweenStates = 4

    static func main() async throws {
        let options = Options(Array(CommandLine.arguments.dropFirst()))
        guard let bytes = try? Data(contentsOf: options.audio), !bytes.isEmpty, bytes.count % 2 == 0 else { stop("cannot read the audio") }
        let samples = bytes.withUnsafeBytes { Array($0.bindMemory(to: Int16.self)) }
        let textFile = options.text.map(newFile) // Before the long part, so that a bad path ends at once.

        let opening = uptime()
        let voice = try EarlyVoice(directory: options.data)
        let openMs = (uptime() - opening) * 1_000

        var start: Double? // Of the audio.
        var controls: [[String: Any]] = []
        @discardableResult
        func perform(_ action: Options.Action, queued: Double) -> String? {
            let called = uptime()
            var result: String?
            switch action {
            case .prepare:
                let names = [LSTX_STARTED.rawValue: "started", LSTX_READY.rawValue: "ready", LSTX_NOT_ALLOWED.rawValue: "not allowed",
                             LSTX_BUSY.rawValue: "busy", LSTX_INVALID.rawValue: "invalid", LSTX_FAILED.rawValue: "failed"]
                result = names[voice.prepare(supplement: options.supplement!, sha256: options.sha256, cache: options.cache!).rawValue]
            case .revoke: voice.allow(false)
            case .allow: voice.allow(true)
            case .unload: voice.unload()
            case .fail: lstx_test_fault(LSTX_FAULT_THROW)
            case .stall: lstx_test_fault(LSTX_FAULT_STALL)
            }
            var entry: [String: Any] = ["action": action.rawValue, "queuedAudioSeconds": queued, "callMs": (uptime() - called) * 1_000]
            entry["elapsed"] = start.map { called - $0 } // None before the audio.
            entry["result"] = result
            controls.append(entry)
            return result
        }

        // This tool is always in the foreground, until --revoke-at.
        voice.allow(true)
        var readySeconds: Double?
        if options.ready {
            let preparing = uptime()
            guard perform(.prepare, queued: 0) == "started" else { stop("the preparation did not start") }
            while voice.status["state"] as? String == "preparing" {
                // The load cannot be interrupted, so this ends the process.
                guard uptime() - preparing < options.readyTimeout else { stop("the encoder was not ready after \(options.readyTimeout) s") }
                try await Task.sleep(for: .milliseconds(50))
            }
            guard voice.status["state"] as? String == "ready" else { stop("the preparation failed: \(voice.status["error"] ?? "")") }
            readySeconds = uptime() - preparing
        }

        let engines = try voice.engines()
        let cpu = processCPU()
        let audioStart = uptime()
        start = audioStart
        let recorder = Recorder(start: audioStart, keepsText: textFile != nil)
        let pipeline = LocalSpeechPipeline(engines: engines) { recorder.receive($0) }
        var states: [[String: Any]] = []
        // A plain CPU run has no states, and does not pay for reading them.
        let watches = options.ready || !options.actions.isEmpty
        func recordState(queued: Double) {
            let status = voice.status, now = uptime() - audioStart
            let stage = (status["stages"] as? [[String: Any]])?.last?["name"] as? String ?? ""
            let state = status["state"] as? String ?? ""
            guard states.last?["state"] as? String != state || states.last?["stage"] as? String != stage else { return }
            states.append(["queuedAudioSeconds": queued, "elapsed": now, "state": state, "stage": stage])
        }
        var actions = options.actions[...]
        for (index, offset) in stride(from: 0, to: samples.count, by: block).enumerated() {
            let queued = Double(offset) / LocalSpeechPipeline.sampleRate
            while let next = actions.first, next.at <= queued {
                actions.removeFirst()
                perform(next.action, queued: queued)
            }
            let end = min(offset + block, samples.count)
            let endSeconds = Double(end) / LocalSpeechPipeline.sampleRate
            if !options.fast {
                let wait = audioStart + endSeconds - uptime()
                if wait > 0 { try await Task.sleep(for: .seconds(wait)) }
            }
            pipeline.accept(Array(samples[offset..<end]), at: Recorder.clock.addingTimeInterval(endSeconds))
            if watches && index % blocksBetweenStates == 0 { recordState(queued: endSeconds) }
        }
        let lastAudio = uptime() - audioStart
        await pipeline.finish()
        let finished = uptime() - audioStart
        let cpuSeconds = processCPU() - cpu
        let audioSeconds = Double(samples.count) / LocalSpeechPipeline.sampleRate
        if watches { recordState(queued: audioSeconds) }

        if let textFile { try recorder.writeTexts(to: textFile) }
        var report: [String: Any] = [
            "schema": "early-voice-exercise-1",
            "note": "Can mix two engines. Not a comparison and not a result of the ANE.",
            "realtime": !options.fast,
            "audioSeconds": audioSeconds,
            "blockSamples": block,
            "openMs": openMs,
            "lastAudioElapsed": lastAudio, "finishedElapsed": finished,
            "processCPUSeconds": cpuSeconds,
            "processCPUPercentOfAudio": cpuSeconds / audioSeconds * 100,
            "processCPUIncludesPreparation": options.actions.contains { $0.action == .prepare },
            "skippedControls": actions.count, // After the end of the audio.
            "pipeline": recorder.report, "encoder": voice.status, "encoderStates": states, "controls": controls,
        ]
        report["readySeconds"] = readySeconds
        FileHandle.standardOutput.write(try JSONSerialization.data(withJSONObject: report, options: [.prettyPrinted, .sortedKeys]))
        print()
    }
}
