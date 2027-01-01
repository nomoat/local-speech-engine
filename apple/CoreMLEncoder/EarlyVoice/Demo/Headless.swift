// The session and the runs of the iPhone app on a Mac, without a screen. Each
// step is a tap or an event of the app, and goes through the same DemoSession and
// DemoRun. Only for tests: the library of this tool has the test functions, which
// no app gets. Mac only.
import Foundation
import LocalSpeechEarlyTest
import LocalSpeechTrial

private let usage = """
usage: early-voice-demo <data folder> <work folder> [--text <new folder>] <step>...

  <data folder>  the eight data files, input.pcm and encoder.supplement, as in
                 Library/Caches/BenchWeights of the app. The digests of the last
                 two were fixed when this tool was built.
  <work folder>  an existing private folder outside the data folder. The model
                 cache and the records go here, as in the container of the app.
  --text         write every text update of each run to run-<n>.jsonl in a new
                 private folder. Without it, no text is kept.

The steps run in the order given. The recording plays at its real speed.

  run            Start. The model is released at the end.
  run:keep       Start, with Keep Model for 20 Seconds turned on.
  run:cpu        Run on CPU Only.
  wait:<s>       nothing happens for this time.
  release        Release Now.
  choice         the switch Keep Model for 20 Seconds is turned off.
  memory         a memory warning.
  resign         a call or the control centre. No run can start until `active`.
  background     the app leaves the screen: `resign`, then the background.
  active         the app is in use again.

A run can have events after commas, such as run:keep,off@20,on@25

  stop  memory  resign  active  background    as above
  off  on        Switch to CPU and Allow Core ML Again
  throw  stall   the next prediction fails, or does not return in time

The time of an event is a second of the audio that was queued. Or it is `open`,
which is before the files are opened, or `end`, which is after the run has
written its record and before the app has taken its result.

Prints one JSON object in each line: first the build, then one for each step.
They have no text, no audio and no paths.
"""

private func stop(_ message: String) -> Never {
    FileHandle.standardError.write(Data((message + "\n").utf8))
    exit(2)
}

private enum Event: String {
    case stop, off, on, memory, resign, active, background, fail = "throw", stall
}

private enum Moment: Equatable {
    case open, audio(Double), end
    var order: Double {
        switch self {
        case .open: return -1
        case .audio(let at): return at
        case .end: return .infinity
        }
    }
}

private struct Timed {
    let name: String
    let event: Event
    let moment: Moment
}

private struct Step {
    enum Kind {
        case run(keep: Bool, accelerated: Bool, events: [Timed])
        case wait(Double)
        case release(String)
        case event(Event)
    }
    let name: String
    let kind: Kind

    init(_ text: String) {
        name = text
        let parts = text.split(separator: ",", omittingEmptySubsequences: false).map(String.init)
        switch parts[0] {
        case "run", "run:keep", "run:cpu":
            var events: [Timed] = []
            for part in parts.dropFirst() {
                let pieces = part.split(separator: "@", omittingEmptySubsequences: false).map(String.init)
                guard pieces.count == 2, let event = Event(rawValue: pieces[0]) else { stop("unknown event: \(part)\n\n\(usage)") }
                let moment: Moment
                let possible: Set<Event>
                switch pieces[1] {
                case "open":
                    moment = .open
                    possible = [.stop, .off, .memory, .resign, .background]
                case "end":
                    moment = .end
                    possible = [.stop, .memory, .resign, .background]
                default:
                    guard let at = Double(pieces[1]), at.isFinite, at >= 0 else { stop("unknown time: \(part)\n\n\(usage)") }
                    moment = .audio(at)
                    possible = [.stop, .off, .on, .memory, .resign, .active, .background, .fail, .stall]
                }
                guard possible.contains(event) else { stop("\(part) cannot happen at that moment") }
                events.append(Timed(name: part, event: event, moment: moment))
            }
            // In the order of their moments, and as given within one moment.
            let sorted = events.enumerated().sorted { ($0.element.moment.order, $0.offset) < ($1.element.moment.order, $1.offset) }.map(\.element)
            kind = .run(keep: parts[0] == "run:keep", accelerated: parts[0] != "run:cpu", events: sorted)
        case "release" where parts.count == 1: kind = .release("user")
        case "choice" where parts.count == 1: kind = .release("choice")
        case "memory" where parts.count == 1: kind = .event(.memory)
        case "resign" where parts.count == 1: kind = .event(.resign)
        case "background" where parts.count == 1: kind = .event(.background)
        case "active" where parts.count == 1: kind = .event(.active)
        default:
            guard parts.count == 1, text.hasPrefix("wait:"), let seconds = Double(text.dropFirst(5)), seconds.isFinite, seconds >= 0, seconds <= 3600 else {
                stop("unknown step: \(text)\n\n\(usage)")
            }
            kind = .wait(seconds)
        }
    }
}

/// The text updates of one run. Called on the queues of the pipeline.
private final class Texts: @unchecked Sendable {
    private let lock = NSLock()
    private var updates: [(utterance: Int, text: String)] = []

    func add(_ utterance: Int, _ text: String) { lock.withLock { updates.append((utterance, text)) } }

    func take() -> [(utterance: Int, text: String)] {
        lock.withLock {
            defer { updates = [] }
            return updates
        }
    }
}

@main
private struct Headless {
    static func emit(_ object: [String: Any]) {
        guard var line = try? JSONSerialization.data(withJSONObject: object, options: .sortedKeys) else { stop("cannot write a line") }
        line.append(10)
        FileHandle.standardOutput.write(line)
    }

    static func json(_ record: Record) -> Any {
        let encoder = JSONEncoder()
        encoder.dateEncodingStrategy = .iso8601
        guard let data = try? encoder.encode(record), let object = try? JSONSerialization.jsonObject(with: data) else { return NSNull() }
        return object
    }

    /// What the screen would show about the model, and what the library says.
    static func describe(_ session: DemoSession) -> [String: Any] {
        let status = session.status, library = session.library
        var model: [String: Any] = [:]
        if let until = status.keptUntil { model["keptForSeconds"] = until - Monotonic.now }
        if let release = status.release {
            var values: [String: Any] = ["reason": release.reason, "secondsAgo": Monotonic.now - release.requestedAt, "canBeSeen": release.canBeSeen]
            values["seenAfter"] = release.seenAfter
            values["footprintAtRequestMiB"] = release.atRequest?.footprintMiB
            values["footprintWhenSeenMiB"] = release.whenSeen?.footprintMiB
            model["release"] = values
        }
        model["libraryState"] = library["state"]
        model["libraryAllowed"] = library["allowed"]
        model["libraryThreadAlive"] = library["threadAlive"]
        model["footprintMiB"] = Measure.memory?.footprintMiB
        return model
    }

    /// Makes a new private file. Never replaces one, and never follows a link.
    static func newFile(_ path: String) -> FileHandle {
        let descriptor = open(path, O_CREAT | O_EXCL | O_NOFOLLOW | O_WRONLY | O_CLOEXEC, 0o600)
        guard descriptor >= 0 else { stop("cannot create a text file: \(String(cString: strerror(errno)))") }
        return FileHandle(fileDescriptor: descriptor, closeOnDealloc: true)
    }

    static func main() async {
        umask(0o077)
        var arguments = Array(CommandLine.arguments.dropFirst())
        guard arguments.count >= 3 else { stop(usage) }
        let data = URL(filePath: arguments.removeFirst()).standardizedFileURL
        let work = URL(filePath: arguments.removeFirst()).standardizedFileURL
        var textFolder: URL?
        if arguments.first == "--text" {
            arguments.removeFirst()
            guard !arguments.isEmpty else { stop(usage) }
            textFolder = URL(filePath: arguments.removeFirst()).standardizedFileURL
        }
        guard !arguments.isEmpty else { stop(usage) }
        let steps = arguments.map(Step.init)
        var isFolder: ObjCBool = false
        guard FileManager.default.fileExists(atPath: work.path(percentEncoded: false), isDirectory: &isFolder), isFolder.boolValue else {
            stop("the work folder does not exist")
        }
        if let textFolder, mkdir(textFolder.path(percentEncoded: false), 0o700) != 0 { stop("the folder for the text must be new") }

        var identity = Build.identity
        identity["device"] = "mac"
        identity["system"] = ProcessInfo.processInfo.operatingSystemVersionString
        let input = Input(data: data, cache: work, audioSHA256: identity["audioSHA256"] ?? "", supplementSHA256: identity["supplementSHA256"] ?? "")
        let store = Store(folder: work.appendingPathComponent("records"))
        let earlier = store.recover() // As the app does when it opens.
        let session = DemoSession(input: input, store: store) {}
        let texts = Texts()
        if textFolder != nil { session.text = { texts.add($0, $1) } }

        var header: [String: Any] = ["schema": "early-voice-demo-headless-1", "identity": identity, "keepSeconds": DemoSession.keepSeconds,
                                     "leftUnreadable": earlier.unreadable,
                                     "note": "The session and the runs of the iPhone app on a Mac. Not a comparison, and not a result of an iPhone."]
        if let record = earlier.record { header["earlierRecord"] = ["schema": record.schema, "outcome": record.outcome?.rawValue ?? ""] }
        emit(header)

        var isActive = true, runs = 0
        func apply(_ event: Event, _ run: DemoRun?) {
            switch event {
            case .stop: run?.stop(.stopped)
            case .off: run?.turnOff(.user)
            case .on: run?.turnOn()
            case .memory: session.memoryWarning(run)
            case .resign:
                session.resignedActive(run)
                isActive = false
            case .background:
                // As on the iPhone, where the app is interrupted before it leaves the screen.
                session.resignedActive(run)
                session.enteredBackground(run)
                isActive = false
            case .active:
                session.becameActive()
                isActive = true
            case .fail: lstx_test_fault(LSTX_FAULT_THROW)
            case .stall: lstx_test_fault(LSTX_FAULT_STALL)
            }
        }

        for step in steps {
            var line: [String: Any] = ["step": step.name]
            switch step.kind {
            case .wait(let seconds): try? await Task.sleep(for: .seconds(seconds))
            case .release(let reason): session.release(by: reason)
            case .event(let event): apply(event, nil)
            case .run(let keep, let accelerated, let events):
                // The app starts a run only while it is in use and has its files.
                let missing = input.missing
                guard isActive, missing.isEmpty else {
                    line["refused"] = isActive ? "files" : "inactive"
                    line["missing"] = missing
                    break
                }
                let tapped = Monotonic.now
                session.becameActive()
                let run = session.start(record: Record(identity: identity, accelerated: accelerated), keep: keep, tapped: tapped) {}
                var skipped: [String] = []
                for timed in events where timed.moment == .open { apply(timed.event, run) }
                let task = Task.detached(priority: .userInitiated) { await run.perform() }
                for timed in events {
                    guard case .audio(let at) = timed.moment else { continue }
                    var reached = false
                    while true {
                        let now = run.current
                        if now.phase == "running", now.queuedSeconds >= at {
                            reached = true
                            break
                        }
                        if now.phase == "closing" || now.outcome != nil { break }
                        try? await Task.sleep(for: .milliseconds(20))
                    }
                    if reached { apply(timed.event, run) } else { skipped.append(timed.name) }
                }
                let result = await task.value
                for timed in events where timed.moment == .end { apply(timed.event, run) }
                session.finish(run, result)
                runs += 1
                line["run"] = runs
                line["saved"] = result.saved
                line["hadModel"] = result.hadModel
                // As the screen shows it. The file has the record as it was written.
                line["record"] = json(run.current)
                if !skipped.isEmpty { line["skippedEvents"] = skipped }
                if let textFolder {
                    let name = "run-\(runs).jsonl"
                    let file = newFile(textFolder.appendingPathComponent(name).path(percentEncoded: false))
                    for update in texts.take() {
                        guard var text = try? JSONSerialization.data(withJSONObject: ["segment": update.utterance, "text": update.text] as [String: Any],
                                                                     options: .sortedKeys) else { stop("cannot write the text") }
                        text.append(10)
                        file.write(text)
                    }
                    line["textFile"] = name
                }
            }
            line["model"] = describe(session)
            emit(line)
        }
    }
}
