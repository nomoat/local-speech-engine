// Runs a recording through Impo's real pipeline, with its voice detection and
// queues, while the ANE encoder is prepared, revoked or fails. Mac only.
import Foundation
import LocalSpeechEarlyTest
import LocalSpeechTrial

private let usage = """
usage: early-voice <data folder> <pcm> [options] > report.json

  --supplement <file> --sha256 <digest> --cache <folder>   for the ANE encoder
  --ready                prepare it first, and start the audio when it is ready
  --prepare-at <s>       start the preparation at this second of the audio
  --revoke-at <s>        the app leaves the foreground
  --allow-at <s>         the app returns
  --unload-at <s>        memory pressure
  --throw-at <s>         the next prediction fails
  --stall-at <s>         the next prediction does not return in time
  --fast                 do not wait for real time
  --text <new file>      write the transcript. Without it, no text is kept.

The audio is headerless 16 kHz mono PCM16. Times can be repeated.
"""

private func stop(_ message: String) -> Never {
    FileHandle.standardError.write(Data((message + "\n").utf8))
    exit(2)
}

private struct Options {
    enum Action: String { case prepare, revoke, allow, unload, fail = "throw", stall }
    var data = URL(filePath: "/"), audio = URL(filePath: "/")
    var supplement: String?, cache: String?, sha256 = "" // As given: the library checks them.
    var text: URL?
    var ready = false, fast = false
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
            case "--text": text = URL(filePath: value)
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

/// What the pipeline reports. Called on its queues.
private final class Recorder: @unchecked Sendable {
    struct Segment {
        var startedAt = 0.0, endedAt = 0.0, end = "", outcome = "open"
        var firstTextAt: Double?, settledAt: Double?
        var text = ""
    }
    private let lock = NSLock()
    private let start: Double
    private var segments: [Int: Segment] = [:]
    private var longestWait = 0.0, overloaded = false, detectorFailed = false
    private var load = LocalSpeechPipeline.Load()

    init(start: Double) { self.start = start }

    func receive(_ update: LocalSpeechPipeline.Update) {
        let now = ProcessInfo.processInfo.systemUptime - start
        lock.withLock {
            switch update {
            case .began(let id, _, _, _): segments[id, default: Segment()].startedAt = now
            case .words(let id, let text):
                segments[id, default: Segment()].text += text
                if segments[id]?.firstTextAt == nil { segments[id]?.firstTextAt = now }
            case .ended(let id, _, let reason):
                segments[id, default: Segment()].endedAt = now
                segments[id]?.end = reason.rawValue
            case .settled(let id), .failed(let id):
                segments[id, default: Segment()].settledAt = now
                if case .failed = update { segments[id]?.outcome = "failed" } else { segments[id]?.outcome = "settled" }
            case .level(_, _, let load):
                self.load = load
                longestWait = max(longestWait, load.waiting)
            case .overloaded: overloaded = true
            case .detectorFailed: detectorFailed = true
            }
        }
    }

    var text: String { lock.withLock { segments.sorted { $0.key < $1.key }.map(\.value.text).joined(separator: "\n") + "\n" } }
    var report: [String: Any] {
        lock.withLock {
            ["heardSeconds": load.heard, "recognizedSeconds": load.recognized, "computeSeconds": load.compute,
             "longestWaitSeconds": longestWait, "overloaded": overloaded, "detectorFailed": detectorFailed,
             "segments": segments.sorted { $0.key < $1.key }.map { id, segment -> [String: Any] in
                 var values: [String: Any] = ["id": id, "startedAt": segment.startedAt, "endedAt": segment.endedAt, "end": segment.end,
                                              "outcome": segment.outcome, "characters": segment.text.count]
                 values["firstTextAt"] = segment.firstTextAt
                 values["settledAt"] = segment.settledAt
                 return values
             }]
        }
    }
}

@main
private struct Exercise {
    static let block = 1_600 // 100 ms.

    static func main() async throws {
        let options = Options(Array(CommandLine.arguments.dropFirst()))
        guard let bytes = try? Data(contentsOf: options.audio), !bytes.isEmpty, bytes.count % 2 == 0 else { stop("cannot read the audio") }
        let samples = bytes.withUnsafeBytes { Array($0.bindMemory(to: Int16.self)) }
        let voice = try EarlyVoice(directory: options.data)

        var controls: [[String: Any]] = []
        func perform(_ action: Options.Action, at: Double) {
            let start = ProcessInfo.processInfo.systemUptime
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
            var entry: [String: Any] = ["action": action.rawValue, "audioSecond": at,
                                        "callMs": (ProcessInfo.processInfo.systemUptime - start) * 1_000]
            entry["result"] = result
            controls.append(entry)
        }

        // This tool is always in the foreground, until --revoke-at.
        voice.allow(true)
        if options.ready {
            perform(.prepare, at: 0)
            while voice.status["state"] as? String == "preparing" { try await Task.sleep(for: .milliseconds(50)) }
            guard voice.status["state"] as? String == "ready" else { stop("the preparation failed: \(voice.status["error"] ?? "")") }
        }

        let start = ProcessInfo.processInfo.systemUptime
        let recorder = Recorder(start: start)
        let pipeline = LocalSpeechPipeline(engines: try voice.engines()) { recorder.receive($0) }
        var states: [[String: Any]] = []
        var actions = options.actions[...]
        for offset in stride(from: 0, to: samples.count, by: block) {
            let second = Double(offset) / LocalSpeechPipeline.sampleRate
            while let next = actions.first, next.at <= second {
                actions.removeFirst()
                perform(next.action, at: second)
            }
            let end = min(offset + block, samples.count)
            if !options.fast {
                let wait = start + Double(end) / LocalSpeechPipeline.sampleRate - ProcessInfo.processInfo.systemUptime
                if wait > 0 { try await Task.sleep(for: .seconds(wait)) }
            }
            pipeline.accept(Array(samples[offset..<end]))
            let status = voice.status
            let stage = (status["stages"] as? [[String: Any]])?.last?["name"] as? String ?? ""
            let state = status["state"] as? String ?? ""
            if states.last?["state"] as? String != state || states.last?["stage"] as? String != stage {
                states.append(["audioSecond": second, "state": state, "stage": stage])
            }
        }
        let lastAudio = ProcessInfo.processInfo.systemUptime - start
        await pipeline.finish()
        let finished = ProcessInfo.processInfo.systemUptime - start

        if let file = options.text {
            guard !FileManager.default.fileExists(atPath: file.path(percentEncoded: false)),
                  FileManager.default.createFile(atPath: file.path(percentEncoded: false), contents: Data(recorder.text.utf8),
                                                 attributes: [.posixPermissions: 0o600]) else { stop("cannot create the text file") }
        }
        let report: [String: Any] = [
            "schema": "early-voice-exercise-1",
            "note": "A mixed run of two engines. Not a comparison and not a result of the ANE.",
            "realtime": !options.fast,
            "audioSeconds": Double(samples.count) / LocalSpeechPipeline.sampleRate,
            "lastAudioAt": lastAudio, "finishedAt": finished,
            "pipeline": recorder.report, "encoder": voice.status, "encoderStates": states, "controls": controls,
        ]
        FileHandle.standardOutput.write(try JSONSerialization.data(withJSONObject: report, options: [.prettyPrinted, .sortedKeys]))
        print()
    }
}
