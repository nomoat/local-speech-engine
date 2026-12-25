// One run of the fixed recording through Impo's real pipeline, and its record.
// Nothing here knows the screen. The text is counted and thrown away.
import CryptoKit
import Foundation
import LocalSpeechTrial

/// Everything that is shown and saved about one run. It has no text, no audio, no
/// file name and no message of the system. All times are seconds since the audio
/// started, unless the name says something else.
struct Record: Codable, Sendable {
    enum Outcome: String, Codable { case completed, stopped, background, failed, ended }
    enum Failure: String, Codable { case recording, data, engine, recognition, storage }
    /// Why the encoder is not wanted now.
    enum Off: String, Codable { case user, memory, busy, unavailable }
    struct Stage: Codable, Equatable { var name: String, ms: Double }
    struct Preparation: Codable {
        var startedAt: Double
        var state = "preparing" // As the library calls it.
        var stages: [Stage] = []
        /// When a look saw it, four times a second. So the real moment is up to
        /// about 0.25 s earlier, and the count can have text from after it.
        var readyAt: Double?
        var textUpdatesWhenSeen: Int?
    }
    struct Control: Codable {
        var action: String, at: Double
        var result: String?
    }
    /// One stretch of speech, as the voice detection cut it.
    struct Speech: Codable {
        var id: Int, beginSample: Int, onsetSample: Int
        var continues: Bool // Cut from a long stretch, so not a new start of speech.
        var beganAt: Double
        var endSample: Int?, end: String?
        var firstTextAt: Double?, lastTextAt: Double?, settledAt: Double?
        var firstTextRoute: String? // "cpu" or "coreML", asked right after the call that gave it.
        var textUpdates = 0, failed = false
    }
    /// One utterance, as the encoder saw it. A group is 160 ms.
    struct Encoder: Codable, Equatable {
        var id: Int, coreMLGroups: Int, cpuGroups: Int, replayedGroups: Int
        var replayMs: Double, cause: String
    }

    static let currentSchema = "early-voice-demo-1"
    var schema = Record.currentSchema
    var run = UUID().uuidString
    var startedAt = Date()
    var stamp = Record.stamp() // Sorts the files, also of two runs in one second.
    var identity: [String: String]
    var accelerated: Bool // Whether this run may use Core ML at all.
    var phase = "opening" // Then running and closing.
    var outcome: Outcome?
    var failure: Failure?
    var audioSeconds = 0.0, queuedSeconds = 0.0, elapsed = 0.0
    var waitingSeconds = 0.0, longestWaitSeconds = 0.0
    var overloaded = false, detectorFailed = false
    var firstTextAt: Double?
    var textUpdates = 0
    var failedCheckpoints = 0 // Then the steps of a run that did not end can be old.
    var off: Off?
    var preparations: [Preparation] = []
    var controls: [Control] = []
    var speech: [Speech] = []
    var encoder: [Encoder] = []

    private static func stamp() -> String {
        let format = DateFormatter()
        format.locale = Locale(identifier: "en_US_POSIX")
        format.timeZone = TimeZone(identifier: "UTC")
        format.dateFormat = "yyyyMMdd-HHmmss-SSS"
        return format.string(from: Date())
    }
}

/// The active run in active.json, and one file for each run that ended. Nothing is
/// replaced or deleted, except the active one.
final class Store: @unchecked Sendable {
    private let folder: URL
    private let queue = DispatchQueue(label: "demo.store", qos: .userInitiated)
    private var isOpen = false

    init(folder: URL) { self.folder = folder }

    /// What the last process left behind gets its own file. Then the newest record
    /// that can be read, and whether the leftover could not be.
    func recover() -> (record: Record?, unreadable: Bool) {
        queue.sync {
            let unreadable = FileManager.default.fileExists(atPath: active.path) && load("active.json") == nil
            try? settleLeftover()
            let names = ((try? FileManager.default.contentsOfDirectory(atPath: folder.path)) ?? []).filter { $0.hasPrefix("run-") && $0.hasSuffix(".json") }
            return (names.sorted().reversed().lazy.compactMap { self.load($0) }.first, unreadable)
        }
    }

    func begin(_ record: Record) throws {
        try queue.sync {
            try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
            try settleLeftover()
            try write(record)
            isOpen = true
        }
    }

    /// Asks for the record in the queue, so that an older one never comes last.
    func update(_ record: () -> Record) -> Bool {
        queue.sync {
            guard isOpen else { return true }
            return (try? write(record())) != nil
        }
    }

    /// One rename makes the last version the result. So a run never has two files.
    func end(_ record: Record) throws {
        try queue.sync {
            isOpen = false
            try write(record)
            try settleLeftover()
        }
    }

    private var active: URL { folder.appendingPathComponent("active.json") }

    private func load(_ name: String) -> Record? {
        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .iso8601
        guard let data = try? Data(contentsOf: folder.appendingPathComponent(name)), let record = try? decoder.decode(Record.self, from: data),
              record.schema == Record.currentSchema else { return nil }
        return record
    }

    private func settleLeftover() throws {
        guard FileManager.default.fileExists(atPath: active.path) else { return }
        guard var record = load("active.json") else {
            // Not readable, for example from another version. Keep it, out of the way.
            try FileManager.default.moveItem(at: active, to: folder.appendingPathComponent("unreadable-\(UUID().uuidString).json"))
            return
        }
        if record.outcome == nil {
            record.outcome = .ended
            try write(record)
        }
        let name = "run-\(record.stamp)-\(record.run.prefix(8)).json"
        try FileManager.default.moveItem(at: active, to: folder.appendingPathComponent(name)) // Fails if it exists.
    }

    /// Replaces the whole file or nothing.
    private func write(_ record: Record) throws {
        let encoder = JSONEncoder()
        encoder.dateEncodingStrategy = .iso8601
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        let partial = folder.appendingPathComponent("partial")
        try encoder.encode(record).write(to: partial)
        let handle = try FileHandle(forWritingTo: partial)
        defer { try? handle.close() }
        try handle.synchronize()
        guard rename(partial.path, active.path) == 0 else { throw CocoaError(.fileWriteUnknown) }
    }
}

/// Files that someone copied into the container of the app.
struct Input: Sendable {
    static let maximumBytes = 5 * 60 * 32_000 // Five minutes.
    let data: URL, cache: URL
    let audioSHA256: String, supplementSHA256: String
    var supplement: URL { data.appendingPathComponent("encoder.supplement") }
    private var audio: URL { data.appendingPathComponent("input.pcm") }

    /// Only for Core ML. The CPU engine works without it.
    var hasSupplement: Bool { size(supplement) > 0 }

    /// Only names and sizes. The digests are checked before each file is used.
    var missing: [String] {
        var names: [String] = []
        for index in 0..<lst_file_count() {
            guard let file = lst_file(index)?.pointee, let name = file.name.map({ String(cString: $0) }) else { continue }
            if size(data.appendingPathComponent(name)) != Int(file.bytes) { names.append(name) }
        }
        let bytes = size(audio)
        if bytes == 0 || bytes % 2 != 0 || bytes > Self.maximumBytes { names.append(audio.lastPathComponent) }
        return names
    }

    func samples() -> [Int16]? {
        let bytes = size(audio)
        guard bytes > 0, bytes % 2 == 0, bytes <= Self.maximumBytes, let content = try? Data(contentsOf: audio),
              SHA256.hash(data: content).map({ String(format: "%02x", $0) }).joined() == audioSHA256 else { return nil }
        return content.withUnsafeBytes { Array($0.bindMemory(to: Int16.self)) }
    }

    /// Zero for anything but a regular file, also for a link.
    private func size(_ url: URL) -> Int {
        guard let values = try? FileManager.default.attributesOfItem(atPath: url.path), values[.type] as? FileAttributeType == .typeRegular else { return 0 }
        return (values[.size] as? NSNumber)?.intValue ?? 0
    }
}

/// Use it once. The calls from the screen only take a short lock, because the
/// library returns from allow, prepare and unload at once.
final class DemoRun: @unchecked Sendable {
    struct Failed: Error { let reason: Record.Failure }
    struct Result: Sendable {
        let record: Record
        let voice: EarlyVoice? // For the next run. The library wants one for the app.
        let saved: Bool
    }

    private static let block = 512 // 32 ms, as in the lab app.
    private static let clock = Date(timeIntervalSinceReferenceDate: 0)

    private let input: Input
    private let store: Store
    private let changed: @Sendable () -> Void // Something is new in current.
    private let lock = NSLock()
    private var record: Record
    private var stopReason: Record.Outcome?
    private var voice: EarlyVoice?
    private var pipeline: LocalSpeechPipeline?
    private var start = 0.0 // Zero until the audio starts.
    private var finishedBefore = 0 // Utterances of earlier runs.

    init(input: Input, store: Store, voice: EarlyVoice?, record: Record, changed: @escaping @Sendable () -> Void) {
        self.input = input; self.store = store; self.voice = voice; self.record = record; self.changed = changed
    }

    private static var now: Double { ProcessInfo.processInfo.systemUptime }
    private var elapsed: Double { start > 0 ? Self.now - start : 0 }
    var current: Record { lock.withLock { record } }

    // MARK: From the screen

    /// Nothing starts after this. A call that the system already runs can still end
    /// later. A run that is already closing keeps its own outcome.
    func stop(_ reason: Record.Outcome) {
        lock.withLock {
            guard record.phase != "closing" else { return }
            stopReason = reason
            record.phase = "closing"
            record.controls.append(.init(action: reason.rawValue, at: elapsed))
            voice?.allow(false)
            voice?.unload()
            pipeline?.cancel()
        }
    }

    /// Also while the files are opened. Then no preparation starts with the audio.
    func turnOff(_ reason: Record.Off) {
        lock.withLock {
            guard record.phase != "closing", record.accelerated else { return }
            record.off = reason
            record.controls.append(.init(action: "off-\(reason.rawValue)", at: elapsed))
            voice?.allow(false)
            if reason == .memory { voice?.unload() }
        }
    }

    func turnOn() {
        lock.withLock {
            guard record.phase == "running", record.accelerated, record.off != nil else { return }
            prepare()
        }
    }

    /// Writes the current state. A failure is counted, for the record and the screen.
    func save() {
        if !store.update({ current }) { lock.withLock { record.failedCheckpoints += 1 } }
    }

    /// Under the lock, so that it cannot come after a stop.
    private func prepare() {
        guard let voice else { return }
        voice.allow(true)
        let at = elapsed
        let result = voice.prepare(supplement: input.supplement.path(percentEncoded: false), sha256: input.supplementSHA256,
                                   cache: input.cache.path(percentEncoded: false))
        let text: String
        switch result {
        case LSTX_STARTED:
            record.off = nil
            record.preparations.append(.init(startedAt: at))
            text = "started"
        case LSTX_READY:
            record.off = nil
            text = "ready"
        default:
            // An earlier load that did not return yet, or no memory.
            voice.allow(false)
            record.off = result == LSTX_BUSY ? .busy : .unavailable
            text = record.off == .busy ? "busy" : "unavailable"
        }
        record.controls.append(.init(action: "on", at: at, result: text))
    }

    // MARK: The run

    func perform() async -> Result {
        var failure: Record.Failure?
        do { try store.begin(current) } catch { return Result(record: end(.storage), voice: voice, saved: false) }
        do { try await play() } catch { failure = (error as? Failed)?.reason ?? .engine }
        let voice = lock.withLock { () -> EarlyVoice? in
            record.phase = "closing" // From here on, nothing can prepare it again.
            self.voice?.allow(false)
            self.voice?.unload()
            return self.voice
        }
        let last = end(failure)
        let saved = (try? store.end(last)) != nil
        // Normally the model is gone soon. A load that the system does not end can
        // stay, and the next run then goes on without it.
        for _ in 0..<20 where voice?.status["threadAlive"] as? Bool == true { try? await Task.sleep(for: .milliseconds(100)) }
        return Result(record: last, voice: voice, saved: saved)
    }

    private func end(_ failure: Record.Failure?) -> Record {
        lock.withLock {
            record.failure = stopReason == nil ? failure : nil
            record.outcome = stopReason ?? (failure == nil ? .completed : .failed)
            return record
        }
    }

    private var stopped: Bool { lock.withLock { stopReason != nil } }

    /// Its detector and recognizer are released when it returns.
    private func play() async throws {
        guard let samples = input.samples() else { throw Failed(reason: .recording) }
        if stopped { return }
        let voice = try open()
        guard let engines = try? voice.engines() else { throw Failed(reason: .engine) }
        let pipeline = LocalSpeechPipeline(engines: engines) { [weak self] in self?.receive($0) }
        defer { lock.withLock { self.pipeline = nil } }
        let ready = lock.withLock { () -> Bool in
            guard stopReason == nil else { return false }
            self.pipeline = pipeline
            finishedBefore = (voice.status["finishedSegments"] as? NSNumber)?.intValue ?? 0
            record.audioSeconds = Double(samples.count) / LocalSpeechPipeline.sampleRate
            record.phase = "running"
            start = Self.now
            if record.accelerated, record.off == nil { prepare() }
            return true
        }
        guard ready else { return }

        let watch = Task.detached { [weak self] in
            while !Task.isCancelled {
                self?.look()
                try? await Task.sleep(for: .milliseconds(250))
            }
        }
        for offset in stride(from: 0, to: samples.count, by: Self.block) {
            let end = min(offset + Self.block, samples.count)
            let seconds = Double(end) / LocalSpeechPipeline.sampleRate
            let wait = lock.withLock { start } + seconds - Self.now
            if wait > 0 { try? await Task.sleep(for: .seconds(wait)) }
            if stopped { break }
            pipeline.accept(Array(samples[offset..<end]), at: Self.clock.addingTimeInterval(seconds))
            lock.withLock { record.queuedSeconds = seconds }
        }
        await pipeline.finish() // After a stop, only for the call that already runs.
        lock.withLock { record.phase = "closing" }
        watch.cancel()
        await watch.value
        look()
        let last = current
        if last.detectorFailed || last.overloaded || last.textUpdates == 0 || last.speech.contains(where: { $0.failed || $0.settledAt == nil }) {
            throw Failed(reason: .recognition)
        }
    }

    private func open() throws -> EarlyVoice {
        if let voice = lock.withLock({ voice }) { return voice }
        guard let new = try? EarlyVoice(directory: input.data) else { throw Failed(reason: .data) }
        lock.withLock { voice = new }
        return new
    }

    // MARK: What happens

    private var looks = 0, lastWrite = 0.0, lastState = "" // Only in look, which never runs twice at once.

    private func look() {
        let state = lock.withLock { () -> String in
            record.elapsed = elapsed
            if let status = voice?.status { read(status) }
            let last = record.preparations.last
            return [last?.state ?? "", last?.stages.last?.name ?? "", String(record.preparations.count), record.off?.rawValue ?? "",
                    String(record.encoder.count), String(record.encoder.last?.replayedGroups ?? 0), record.phase].joined(separator: "|")
        }
        let isNew = state != lastState
        lastState = state
        if isNew || looks % 2 == 0 { changed() }
        looks += 1
        if isNew || Self.now - lastWrite > 5 {
            save()
            lastWrite = Self.now
        }
    }

    private func read(_ status: [String: Any]) {
        let number = { (value: Any?) in (value as? NSNumber)?.doubleValue ?? 0 }
        if var preparation = record.preparations.popLast() {
            preparation.state = status["state"] as? String ?? preparation.state
            preparation.stages = (status["stages"] as? [[String: Any]] ?? []).map { Record.Stage(name: $0["name"] as? String ?? "", ms: number($0["ms"])) }
            if preparation.state == "ready", preparation.readyAt == nil {
                preparation.readyAt = elapsed
                preparation.textUpdatesWhenSeen = record.textUpdates
            }
            record.preparations.append(preparation)
        }
        // The library keeps the last 32. Two looks never miss that many.
        for value in status["recentSegments"] as? [[String: Any]] ?? [] {
            let id = Int(number(value["id"])) - finishedBefore
            guard id > 0 else { continue }
            let segment = Record.Encoder(id: id, coreMLGroups: Int(number(value["acceleratedGroups"])), cpuGroups: Int(number(value["nativeGroups"])),
                                         replayedGroups: Int(number(value["replayedGroups"])), replayMs: number(value["replayMs"]),
                                         cause: value["nativeCause"] as? String ?? "")
            if let index = record.encoder.firstIndex(where: { $0.id == id }) { record.encoder[index] = segment } else { record.encoder.append(segment) }
        }
    }

    /// The recognizer calls this right after its push, so the newest utterance is its own.
    private var routeNow: String? {
        guard let last = (voice?.status["recentSegments"] as? [[String: Any]])?.last else { return nil }
        return ((last["nativeGroups"] as? NSNumber)?.intValue ?? 0) > 0 ? "cpu" : "coreML"
    }

    /// On the queues of the pipeline.
    private func receive(_ update: LocalSpeechPipeline.Update) {
        let sample = { (date: Date) in Int((date.timeIntervalSince(Self.clock) * LocalSpeechPipeline.sampleRate).rounded()) }
        lock.withLock {
            let now = elapsed
            func change(_ id: Int, _ body: (inout Record.Speech) -> Void) {
                if let index = record.speech.lastIndex(where: { $0.id == id }) { body(&record.speech[index]) }
            }
            switch update {
            case .began(let id, let startedAt, let onset, let continues):
                record.speech.append(.init(id: id, beginSample: sample(startedAt), onsetSample: sample(onset), continues: continues, beganAt: now))
            case .words(let id, _):
                record.textUpdates += 1
                if record.firstTextAt == nil { record.firstTextAt = now }
                change(id) {
                    $0.textUpdates += 1
                    if $0.firstTextAt == nil {
                        $0.firstTextAt = now
                        $0.firstTextRoute = routeNow
                    }
                    $0.lastTextAt = now
                }
            case .ended(let id, let date, let reason):
                change(id) { $0.endSample = sample(date); $0.end = reason.rawValue }
            case .settled(let id): change(id) { $0.settledAt = now }
            case .failed(let id): change(id) { $0.settledAt = now; $0.failed = true }
            case .level(_, _, let load):
                record.waitingSeconds = load.waiting
                record.longestWaitSeconds = max(record.longestWaitSeconds, load.waiting)
            case .overloaded: record.overloaded = true
            case .detectorFailed: record.detectorFailed = true
            }
        }
    }
}
