// One run of the fixed recording through Impo's real pipeline, and its record.
// Nothing here knows the screen. The text is counted and thrown away.
import CryptoKit
import Foundation
import LocalSpeechTrial

/// Seconds of a clock that only goes forward. Only differences are kept, never
/// the value itself.
enum Monotonic {
    static var now: Double { ProcessInfo.processInfo.systemUptime }
}

/// Public counters of this process. A value that the system does not give is nil.
enum Measure {
    /// User and system time, in seconds. Work in system services is not in it.
    static var cpu: Double {
        var usage = rusage()
        getrusage(RUSAGE_SELF, &usage)
        let seconds = { (time: timeval) in Double(time.tv_sec) + Double(time.tv_usec) / 1e6 }
        return seconds(usage.ru_utime) + seconds(usage.ru_stime)
    }

    static var memory: Record.Memory? {
        var info = task_vm_info_data_t()
        let whole = MemoryLayout<task_vm_info_data_t>.size
        var count = mach_msg_type_number_t(whole / MemoryLayout<integer_t>.size)
        let result = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) { task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count) }
        }
        guard result == KERN_SUCCESS else { return nil }
        // An older system fills less of the structure. What it left out stays nil.
        let filled = Int(count) * MemoryLayout<integer_t>.size
        func megabytes(_ path: KeyPath<task_vm_info_data_t, Int64>) -> Double? {
            let end = MemoryLayout<task_vm_info_data_t>.offset(of: path).map { $0 + MemoryLayout<Int64>.size } ?? whole
            return end <= filled ? Double(info[keyPath: path]) / 1_048_576 : nil
        }
        return .init(footprintMiB: Double(info.phys_footprint) / 1_048_576, neuralInsideMiB: megabytes(\.ledger_tag_neural_footprint),
                     neuralOutsideMiB: megabytes(\.ledger_tag_neural_nofootprint_total))
    }
}

/// What lstat says about files: that they are still the ones that were checked.
/// It does not read them. So it finds a file that was replaced, removed, made a
/// link or made unreadable, and a change that sets a new time. It does not find
/// bytes that someone changes in place and then sets the times back. The fixed
/// files must not be changed while the app uses them. Never saved.
struct Fingerprint: Equatable, Sendable {
    private var entries: [String: [Int64]] = [:]

    /// Nil unless every one is a regular file that can be read.
    static func files(_ urls: [URL]) -> Fingerprint? {
        var result = Fingerprint()
        for url in urls {
            let path = url.path(percentEncoded: false)
            guard let file = Self.entry(path, type: S_IFREG), access(path, R_OK) == 0 else { return nil }
            result.entries[url.lastPathComponent] = file
        }
        return result
    }

    /// A folder with everything below it. Nil if anything is not a folder or a
    /// regular file, such as a link, or if there is too much.
    static func tree(_ root: URL) -> Fingerprint? {
        let path = root.path(percentEncoded: false)
        guard let top = Self.entry(path, type: S_IFDIR), let names = try? FileManager.default.subpathsOfDirectory(atPath: path),
              names.count <= 4096 else { return nil }
        var result = Fingerprint()
        result.entries[""] = top
        for name in names {
            guard let item = Self.entry(path + "/" + name, type: S_IFREG) ?? Self.entry(path + "/" + name, type: S_IFDIR) else { return nil }
            result.entries[name] = item
        }
        return result
    }

    private static func entry(_ path: String, type: mode_t) -> [Int64]? {
        var info = stat()
        guard lstat(path, &info) == 0, info.st_mode & S_IFMT == type else { return nil }
        return [Int64(info.st_dev), Int64(bitPattern: UInt64(info.st_ino)), Int64(info.st_size), Int64(info.st_mtimespec.tv_sec),
                Int64(info.st_mtimespec.tv_nsec), Int64(info.st_ctimespec.tv_sec), Int64(info.st_ctimespec.tv_nsec)]
    }
}

/// The files behind a model that stays loaded after a run.
struct Seal: Sendable {
    let supplement: Fingerprint, cache: Fingerprint
}

/// A model that a run left loaded, and the moment of that decision.
struct Kept: Sendable {
    let seal: Seal
    let since: Double
}

/// Everything that is shown and saved about one run. It has no text, no audio, no
/// file name and no message of the system. All times are seconds since the audio
/// started, unless the name says something else.
struct Record: Codable, Sendable {
    enum Outcome: String, Codable { case completed, stopped, background, failed, ended }
    enum Failure: String, Codable { case recording, data, engine, recognition, storage }
    /// Why the encoder is not wanted now.
    enum Off: String, Codable { case user, memory, busy, unavailable, inactive }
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

    /// Seconds from one clock that only goes forward. A date is never used.
    struct Timing: Codable {
        var audioCheck: Double? // Reading and checking the recording.
        var open: Double? // Opening the CPU engine, or checking that the open one still fits the files.
        var engineWasOpen: Bool? // From an earlier run of this launch. Then `open` is only that check.
        var tapToAudio: Double? // From the tap to the first audio.
        var tapToFirstText: Double? // From the tap to the first text that is not empty.
    }
    /// One look at the process. Neural memory can be inside the footprint or
    /// outside it, so the three numbers are never added.
    struct Memory: Codable {
        var footprintMiB: Double
        var neuralInsideMiB: Double?, neuralOutsideMiB: Double?
    }
    struct MemoryLog: Codable {
        var atTap: Memory?, atAudio: Memory?, atReady: Memory?, atEnd: Memory?
        var highest: Memory? // The look with the largest footprint, about one each second.
        var looks = 0
    }
    /// CPU time of the whole process, in seconds.
    struct CPU: Codable {
        var beforeAudio: Double? // From the tap: checks and opening.
        var audioUntilReady: Double? // From the first audio until the model was seen ready. Recognition runs in the same time.
        var audio: Double? // From the first audio to the end of the run.
        var includesPreparation: Bool? // A model was prepared during the audio, so `audio` has both.
    }
    /// A model that an earlier run of this launch left loaded.
    struct Reuse: Codable {
        var offered: Bool // It was still there when this run started.
        /// "reused", or why not. Released before this run: "expired", "user", "choice",
        /// "cpuOnly", "background", "inactive", "memory", or what refused it after the
        /// record of its run was written. Refused by the check of this run: "data",
        /// "supplement", "cache". Else "gone", "unverified" or "unused".
        var result: String
        var heldSeconds: Double? // From the end of that run to this start, or to its release.
        var checkSeconds: Double? // The check of the files for this run.
    }
    /// What this run did with its model at the end.
    struct Retention: Codable {
        var requested: Bool
        var kept: Bool // The decision when the record was written. A later release is in the next record.
        var reason: String // "kept", or why it was released.
        var seconds: Double?
    }

    /// The last release of a model before this run, as this launch saw it. The
    /// record of the run that had the model was already written by then.
    struct Release: Codable {
        var reason: String
        var secondsBeforeTap: Double // From the request to the tap of this run.
        /// From the request until a look found that the thread of the model had
        /// ended, four times a second. Nil if no look found that before this tap.
        /// It does not say when the system took the memory back.
        var secondsUntilSeen: Double?
        var atRequest: Memory?, whenSeen: Memory?
    }

    static let currentSchema = "early-voice-demo-2"
    /// Version 1 has none of the optional values below. Its other values mean the same.
    static let readableSchemas: Set = ["early-voice-demo-1", currentSchema]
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
    // Since schema 2. All optional, so that a record of schema 1 still reads.
    var timing: Timing?
    var cpu: CPU?
    var memory: MemoryLog?
    var reuse: Reuse?
    var retention: Retention?
    var releaseBefore: Release?
    var modelState: String? // The last state that the library reported.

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
              Record.readableSchemas.contains(record.schema) else { return nil }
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
    /// The only folder that the library uses for its models.
    var models: URL { cache.appendingPathComponent("LocalSpeechEarlyVoice") }
    private static let maximumSupplementBytes = 5 << 20 // As the library.

    /// The eight fixed files, as they are now. Nil if one is missing, a link or unreadable.
    var dataFingerprint: Fingerprint? {
        var urls: [URL] = []
        for index in 0..<lst_file_count() {
            guard let name = lst_file(index)?.pointee.name.map({ String(cString: $0) }) else { return nil }
            urls.append(data.appendingPathComponent(name))
        }
        return Fingerprint.files(urls)
    }

    /// Reads the small supplement and checks its digest. Not for the main thread.
    var supplementIsValid: Bool {
        let bytes = size(supplement)
        guard bytes > 0, bytes <= Self.maximumSupplementBytes, let content = try? Data(contentsOf: supplement) else { return false }
        return SHA256.hash(data: content).map { String(format: "%02x", $0) }.joined() == supplementSHA256
    }

    /// What a model that stays loaded was made from. Nil if that cannot be told.
    var seal: Seal? {
        guard let supplement = Fingerprint.files([supplement]), let cache = Fingerprint.tree(models) else { return nil }
        return Seal(supplement: supplement, cache: cache)
    }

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
        let data: Fingerprint? // The fixed files that this engine was opened from.
        let saved: Bool
        /// The run started a preparation, or an earlier run left it a model. So its
        /// end is a release, unless the caller takes the model with handOver.
        let hadModel: Bool
    }
    /// What an earlier run of this launch left.
    struct Start {
        var voice: EarlyVoice?
        var data: Fingerprint?
        var offer: Seal? // Its model is still loaded.
        var heldSeconds: Double?
        var keep = false // Leave the model of this run loaded, if everything went well.
        var tapped = Monotonic.now
        var cpuAtTap = Measure.cpu
        var isActive: @Sendable () -> Bool = { true } // The app is in the foreground and in use.
        #if os(macOS)
        /// Only in the Mac tool, which compares the text with a reference. The app
        /// has no such thing, and keeps no text.
        var text: (@Sendable (_ utterance: Int, _ text: String) -> Void)?
        #endif
    }

    private static let block = 512 // 32 ms, as in the lab app.
    private static let clock = Date(timeIntervalSinceReferenceDate: 0)

    private let input: Input
    private let store: Store
    private let changed: @Sendable () -> Void // Something is new in current.
    private let options: Start
    private let lock = NSLock()
    private var record: Record
    private var stopReason: Record.Outcome?
    private var voice: EarlyVoice?
    private var data: Fingerprint?
    private var pipeline: LocalSpeechPipeline?
    private var start = 0.0 // Zero until the audio starts.
    private var cpuAtAudio = 0.0
    private var finishedBefore = 0 // Utterances of earlier runs.
    // The model of an earlier run. Usable only after the files were checked for this run.
    private var offerIsValid = false
    private var preparedOnce = false
    private var hadModel: Bool
    // Why the model must not stay loaded after this run. Set in every phase.
    private var denied: String?
    // The model stays loaded for the caller, until the caller has taken it.
    private var kept: Kept?
    private var handedOver = false

    init(input: Input, store: Store, start: Start, record: Record, changed: @escaping @Sendable () -> Void) {
        self.input = input; self.store = store; self.options = start; self.voice = start.voice; self.data = start.data
        self.record = record; self.changed = changed
        hadModel = start.offer != nil
    }

    private var elapsed: Double { start > 0 ? Monotonic.now - start : 0 }
    var current: Record { lock.withLock { record } }

    // MARK: From the screen

    /// Nothing starts after this. A call that the system already runs can still end
    /// later. A run that is already closing keeps its own outcome, but its model
    /// does not stay loaded.
    func stop(_ reason: Record.Outcome) {
        lock.withLock {
            deny(reason.rawValue)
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
    /// The model stays loaded, except after a memory warning. After a warning or an
    /// interruption, it does not stay loaded after the run either.
    func turnOff(_ reason: Record.Off) {
        lock.withLock {
            if reason == .memory || reason == .inactive { deny(reason.rawValue) }
            guard record.phase != "closing", record.accelerated, record.off != reason else { return }
            record.off = reason
            record.controls.append(.init(action: "off-\(reason.rawValue)", at: elapsed))
            voice?.allow(false)
            if reason == .memory { voice?.unload() }
        }
    }

    /// Only a person calls this, and only while the app is in use.
    func turnOn() {
        lock.withLock {
            guard record.phase == "running", record.accelerated, record.off != nil else { return }
            guard options.isActive() else {
                record.controls.append(.init(action: "on", at: elapsed, result: "inactive"))
                return
            }
            prepare()
        }
    }

    /// The model of this run must not stay loaded, whatever the phase. For events
    /// that come while the run closes, such as the background.
    func refuseToKeep(_ reason: String) { lock.withLock { deny(reason) } }

    /// The caller takes the model that this run left loaded, once. Nil if there is
    /// none, also if something refused it in the meantime. Then it is released.
    func handOver() -> Kept? {
        lock.withLock {
            guard let kept, denied == nil, !handedOver else { return nil }
            handedOver = true
            return kept
        }
    }

    /// What refused the model of this run first, if anything did.
    var denial: String? { lock.withLock { denied } }

    /// Under the lock. After the hand-over the caller is responsible.
    private func deny(_ reason: String) {
        if denied == nil { denied = reason }
        guard kept != nil, !handedOver else { return }
        kept = nil
        voice?.allow(false)
        voice?.unload()
        record.retention = .init(requested: options.keep, kept: false, reason: reason)
    }

    /// Writes the current state. A failure is counted, for the record and the screen.
    func save() {
        if !store.update({ current }) { lock.withLock { record.failedCheckpoints += 1 } }
    }

    /// Under the lock, so that it cannot come after a stop. Only the first call of
    /// a run can take the model of an earlier run. A later one, after Switch to CPU, finds
    /// the model of this same run, which is no reuse.
    private func prepare() {
        guard let voice else { return }
        let first = !preparedOnce
        preparedOnce = true
        voice.allow(true)
        let at = elapsed
        let result = voice.prepare(supplement: input.supplement.path(percentEncoded: false), sha256: input.supplementSHA256,
                                   cache: input.cache.path(percentEncoded: false))
        let text: String
        switch result {
        case LSTX_STARTED:
            record.off = nil
            record.preparations.append(.init(startedAt: at))
            hadModel = true
            text = "started"
        case LSTX_READY where first && !offerIsValid:
            // A loaded model that nothing checked for this run. The library does not
            // look at its arguments then, so it is given up and not used.
            voice.allow(false)
            voice.unload()
            record.off = .unavailable
            hadModel = true
            text = "unverified"
        case LSTX_READY:
            record.off = nil
            text = first ? "reused" : "ready"
        default:
            // An earlier load that did not return yet, or no memory.
            voice.allow(false)
            record.off = result == LSTX_BUSY ? .busy : .unavailable
            text = record.off == .busy ? "busy" : "unavailable"
        }
        if first, record.reuse?.offered == true, record.reuse?.result == "checked" {
            record.reuse?.result = text == "reused" ? "reused" : "gone"
        } else if text == "unverified", record.reuse == nil {
            record.reuse = .init(offered: false, result: "unverified")
        }
        record.controls.append(.init(action: "on", at: at, result: text))
    }

    // MARK: The run

    func perform() async -> Result {
        var failure: Record.Failure?
        do { try store.begin(current) } catch {
            lock.withLock {
                record.phase = "closing"
                voice?.allow(false)
                voice?.unload() // Also a model that an earlier run left.
                record.retention = .init(requested: options.keep, kept: false, reason: "storage")
            }
            _ = end(.storage)
            return result(saved: false)
        }
        do { try await play() } catch { failure = (error as? Failed)?.reason ?? .engine }
        // From here on, nothing can prepare the model again. Its permission ends with
        // the run. It is released now, unless every condition for keeping it holds so far.
        let first = lock.withLock { () -> String? in
            record.phase = "closing"
            voice?.allow(false)
            record.modelState = voice?.status["state"] as? String ?? record.modelState
            let reason = refusal(failure)
            if reason != nil { voice?.unload() }
            if record.reuse?.result == "checked" { record.reuse?.result = "unused" }
            // Read first. A value of the record on the right of `record.cpu?.x =` would be
            // read while the record is being changed, and that ends the process.
            let prepared = !record.preparations.isEmpty
            record.cpu?.audio = start > 0 ? Measure.cpu - cpuAtAudio : nil
            record.cpu?.includesPreparation = prepared
            record.memory?.atEnd = Measure.memory
            return reason
        }
        // Outside the lock, because it looks at files.
        let seal = first == nil ? input.seal : nil
        let last = lock.withLock { () -> Record in
            record.failure = stopReason == nil ? failure : nil
            record.outcome = stopReason ?? (failure == nil ? .completed : .failed)
            // The last moment before the record is written. A refusal can have come
            // since the first look. Without a seal, nothing could check the model later.
            let reason = first ?? denied ?? (seal == nil ? "cache" : nil)
            if let seal, reason == nil { kept = Kept(seal: seal, since: Monotonic.now) } else { voice?.unload() }
            record.retention = .init(requested: options.keep, kept: reason == nil, reason: reason ?? "kept",
                                     seconds: reason == nil ? DemoSession.keepSeconds : nil)
            return record
        }
        let saved = (try? store.end(last)) != nil
        if !saved { lock.withLock { deny("storage") } }
        // Does not wait for the thread of the model. While it still loads or releases
        // one, the library refuses another, and the next run says so and uses the CPU.
        return result(saved: saved)
    }

    private func result(saved: Bool) -> Result {
        lock.withLock { Result(record: record, voice: voice, data: data, saved: saved, hadModel: hadModel) }
    }

    /// Under the lock, after the run. Why its model cannot stay loaded, or nil.
    private func refusal(_ failure: Record.Failure?) -> String? {
        if !record.accelerated { return "cpuOnly" }
        if !options.keep { return "notRequested" }
        if let denied { return denied }
        if let stopReason { return stopReason.rawValue }
        if failure != nil { return "failed" }
        if let off = record.off { return "off-\(off.rawValue)" }
        if record.failedCheckpoints > 0 { return "warnings" }
        // An utterance that had to return to the CPU engine for a fault. Before the
        // state, because a failed prediction also leaves a model that is not ready.
        if record.encoder.contains(where: { ["prediction failed", "prediction timed out", "no memory"].contains($0.cause) }) { return "fallback" }
        if record.modelState != "ready" { return "notReady" }
        if !options.isActive() { return "inactive" }
        return nil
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
        var mark = Monotonic.now
        // Since the last call.
        let lap = { () -> Double in
            let now = Monotonic.now
            defer { mark = now }
            return now - mark
        }
        lock.withLock { record.timing = .init() }
        let samples = input.samples()
        lock.withLock { record.timing?.audioCheck = lap() }
        guard let samples else { throw Failed(reason: .recording) }
        if stopped { return }
        let voice = try open()
        lock.withLock { record.timing?.open = lap() }
        if stopped { return }
        checkOffer()
        guard let engines = try? voice.engines() else { throw Failed(reason: .engine) }
        let pipeline = LocalSpeechPipeline(engines: engines) { [weak self] in self?.receive($0) }
        defer { lock.withLock { self.pipeline = nil } }
        let ready = lock.withLock { () -> Bool in
            guard stopReason == nil else { return false }
            self.pipeline = pipeline
            finishedBefore = (voice.status["finishedSegments"] as? NSNumber)?.intValue ?? 0
            record.audioSeconds = Double(samples.count) / LocalSpeechPipeline.sampleRate
            record.phase = "running"
            start = Monotonic.now
            cpuAtAudio = Measure.cpu
            record.timing?.tapToAudio = start - options.tapped
            record.cpu = .init(beforeAudio: cpuAtAudio - options.cpuAtTap)
            record.memory?.atAudio = Measure.memory
            if record.accelerated, record.off == nil {
                if options.isActive() { prepare() } else {
                    record.off = .inactive
                    record.controls.append(.init(action: "off-inactive", at: 0))
                }
            }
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
            let wait = lock.withLock { start } + seconds - Monotonic.now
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

    /// The engine of an earlier run only if the eight fixed files are still the
    /// ones it was opened from. Else a new one, which checks their digests. Only
    /// lstat for the first case, so a second run does not read 300 MiB again.
    private func open() throws -> EarlyVoice {
        let now = input.dataFingerprint
        if let voice = lock.withLock({ voice }) {
            if let now, now == lock.withLock({ data }) {
                lock.withLock { record.timing?.engineWasOpen = true }
                return voice
            }
            // Changed, missing or not readable. Its model goes with it.
            lock.withLock {
                voice.allow(false)
                voice.unload()
                self.voice = nil
                data = nil
            }
        }
        lock.withLock { record.timing?.engineWasOpen = false }
        guard let new = try? EarlyVoice(directory: input.data) else { throw Failed(reason: .data) }
        // The same before and after, so the fingerprint belongs to what was checked.
        guard let now, now == input.dataFingerprint else { throw Failed(reason: .data) }
        lock.withLock {
            voice = new
            data = now
        }
        return new
    }

    /// A model that stayed loaded is used only if its files are still the same. The
    /// supplement is small and is read again. The compiled models are not, because
    /// the loaded model does not read them again either. This never stops the CPU
    /// engine: without a valid offer, the run goes on as a first one.
    private func checkOffer() {
        guard let offer = options.offer else { return }
        let began = Monotonic.now
        var problem: String?
        if lock.withLock({ record.timing?.engineWasOpen }) != true { problem = "data" }
        else if Fingerprint.files([input.supplement]) != offer.supplement || !input.supplementIsValid { problem = "supplement" }
        else if Fingerprint.tree(input.models) != offer.cache { problem = "cache" }
        lock.withLock {
            record.reuse = .init(offered: true, result: problem ?? "checked", heldSeconds: options.heldSeconds, checkSeconds: Monotonic.now - began)
            offerIsValid = problem == nil
            if problem != nil {
                voice?.allow(false)
                voice?.unload()
            }
        }
    }

    // MARK: What happens

    private var looks = 0, lastWrite = 0.0, lastState = "" // Only in look, which never runs twice at once.

    private func look() {
        let state = lock.withLock { () -> String in
            record.elapsed = elapsed
            if let status = voice?.status { read(status) }
            // One look in four, about once a second.
            if looks % 4 == 0, let memory = Measure.memory {
                record.memory?.looks += 1
                if memory.footprintMiB > record.memory?.highest?.footprintMiB ?? 0 { record.memory?.highest = memory }
            }
            let last = record.preparations.last
            return [last?.state ?? "", last?.stages.last?.name ?? "", String(record.preparations.count), record.off?.rawValue ?? "",
                    String(record.encoder.count), String(record.encoder.last?.replayedGroups ?? 0), record.phase, record.modelState ?? ""].joined(separator: "|")
        }
        let isNew = state != lastState
        lastState = state
        if isNew || looks % 2 == 0 { changed() }
        looks += 1
        if isNew || Monotonic.now - lastWrite > 5 {
            save()
            lastWrite = Monotonic.now
        }
    }

    private func read(_ status: [String: Any]) {
        let number = { (value: Any?) in (value as? NSNumber)?.doubleValue ?? 0 }
        record.modelState = status["state"] as? String ?? record.modelState
        // Stages belong to a preparation of this run. A reused model has none, so
        // the stages of the run that loaded it are never copied here.
        if var preparation = record.preparations.popLast() {
            preparation.state = status["state"] as? String ?? preparation.state
            preparation.stages = (status["stages"] as? [[String: Any]] ?? []).map { Record.Stage(name: $0["name"] as? String ?? "", ms: number($0["ms"])) }
            if preparation.state == "ready", preparation.readyAt == nil {
                preparation.readyAt = elapsed
                preparation.textUpdatesWhenSeen = record.textUpdates
                if !record.preparations.contains(where: { $0.readyAt != nil }) {
                    record.cpu?.audioUntilReady = Measure.cpu - cpuAtAudio
                    record.memory?.atReady = Measure.memory
                }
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
            case .words(let id, let text):
                record.textUpdates += 1
                if record.firstTextAt == nil { record.firstTextAt = now }
                // Only its length is looked at. The text is not kept.
                if !text.isEmpty, record.timing?.tapToFirstText == nil { record.timing?.tapToFirstText = Monotonic.now - options.tapped }
                #if os(macOS)
                options.text?(id, text)
                #endif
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

/// A value that several threads read and set.
final class Flag: @unchecked Sendable {
    private let lock = NSLock()
    private var stored: Bool
    init(_ value: Bool) { stored = value }
    var value: Bool {
        get { lock.withLock { stored } }
        set { lock.withLock { stored = newValue } }
    }
}

/// Everything that outlives one run in this launch: the open engine, and a model
/// that can stay loaded for a short time. No screen here, so a command line
/// program can use the same logic. Nothing starts by itself: only start, which a
/// person calls, makes a run. After perform, give the run and its result to finish.
/// Until then, tell the run about stops, warnings and interruptions, and always
/// tell this object too.
final class DemoSession: @unchecked Sendable {
    static let keepSeconds = 20.0

    /// For the screen. Times are seconds of the monotonic clock, and never saved.
    struct Status: Sendable {
        var keptUntil: Double? // A model is loaded and waits for the next run.
        var release: Release? // The last request to release a model.
    }
    /// A request and its end are two events: the library returns at once and
    /// releases the model on its own thread. The memory is a third, which only the
    /// system decides.
    struct Release: Sendable {
        var reason: String
        var requestedAt: Double
        /// How long after the request a look found that the thread of the model had
        /// ended, four times a second. Nil while no look found that.
        var seenAfter: Double?
        /// False if nothing looks any more: the engine was closed, or a run started
        /// that could make a new thread, which a look could not tell from the old one.
        var canBeSeen = true
        var atRequest: Record.Memory?, whenSeen: Record.Memory?
    }

    private let input: Input
    private let store: Store
    private let changed: @Sendable () -> Void
    private let lock = NSLock()
    private var voice: EarlyVoice?
    private var data: Fingerprint?
    private var kept: Kept?
    private let active = Flag(true) // Its own lock, because a run asks while it holds its own.
    private var state = Status()
    // Each kept model and each watch has its own number. A timer or a watch with an
    // older number does nothing. So it can neither release a newer model nor keep
    // one longer, and it never reports on another thread.
    private var keepNumber = 0, watchNumber = 0
    private var timer: DispatchSourceTimer?
    // What happened to the last kept model before a run could take it.
    private var lost: (reason: String, heldSeconds: Double?)?
    private var releaseIsRecorded = true
    #if os(macOS)
    /// Only in the Mac tool, which compares the text with a reference and looks at
    /// the library. Set it before the first run. The app has no such thing.
    var text: (@Sendable (_ utterance: Int, _ text: String) -> Void)?
    var library: [String: Any] { lock.withLock { voice?.status ?? [:] } }
    #endif

    init(input: Input, store: Store, changed: @escaping @Sendable () -> Void) {
        self.input = input; self.store = store; self.changed = changed
    }

    var status: Status { lock.withLock { state } }

    // MARK: Events of the app
    // `run` is the one that finish has not got yet, if there is one. The screen and
    // the Mac tool both call these, on one thread, so that they react the same way.

    func memoryWarning(_ run: DemoRun?) {
        run?.turnOff(.memory) // Also refuses to keep the model, in every phase.
        release(by: "memory")
    }

    /// A call, the control centre or the app switcher. The run goes on with the CPU
    /// engine, and no model stays loaded after it. Core ML comes back only if a
    /// person allows it again.
    func resignedActive(_ run: DemoRun?) {
        run?.turnOff(.inactive)
        setActive(false)
    }

    /// Waits for one small file, because the system can suspend the app right after this.
    func enteredBackground(_ run: DemoRun?) {
        run?.stop(.background)
        setActive(false, reason: "background")
        run?.save()
    }

    func becameActive() { setActive(true) }

    // MARK: Runs

    /// A person starts a run. Only a run that may use Core ML can take a kept
    /// model, and only before its time is over. Else the model is released first.
    func start(record: Record, keep: Bool, tapped: Double = Monotonic.now, changed: @escaping @Sendable () -> Void) -> DemoRun {
        let run = lock.withLock { () -> DemoRun in
            var record = record
            var start = DemoRun.Start(voice: voice, data: data, keep: keep && record.accelerated, tapped: tapped)
            start.isActive = { [active] in active.value }
            #if os(macOS)
            start.text = text
            #endif
            // First, because a release below belongs to the record of the next run.
            if let release = state.release, !releaseIsRecorded {
                record.releaseBefore = .init(reason: release.reason, secondsBeforeTap: tapped - release.requestedAt, secondsUntilSeen: release.seenAfter,
                                             atRequest: release.atRequest, whenSeen: release.whenSeen)
                releaseIsRecorded = true
            }
            if let kept {
                let held = tapped - kept.since
                if !record.accelerated {
                    release("cpuOnly")
                } else if held >= Self.keepSeconds {
                    release("expired") // The timer had no turn yet.
                } else {
                    // The run has it now. No timer can release it any more.
                    start.offer = kept.seal
                    start.heldSeconds = held
                    record.reuse = .init(offered: true, result: "unused", heldSeconds: held)
                    self.kept = nil
                    endTimer()
                    state.keptUntil = nil
                }
            }
            if let lost {
                record.reuse = .init(offered: false, result: lost.reason, heldSeconds: lost.heldSeconds)
                self.lost = nil
            }
            if record.accelerated {
                // This run can make a new thread for a model. No look can tell it from
                // one that still ends, so nothing looks at that one any more.
                watchNumber += 1
                if state.release?.seenAfter == nil { state.release?.canBeSeen = false }
            }
            record.memory = .init(atTap: Measure.memory)
            return DemoRun(input: input, store: store, start: start, record: record, changed: changed)
        }
        self.changed()
        return run
    }

    /// After perform. Takes the engine for the next run, and the model if the run
    /// kept it and nothing has refused that since.
    func finish(_ run: DemoRun, _ result: DemoRun.Result) {
        lock.withLock {
            // The engine that was asked to release is gone, and its thread with it.
            if voice !== result.voice, state.release?.seenAfter == nil { state.release?.canBeSeen = false }
            voice = result.voice
            data = result.data
            if !active.value { run.refuseToKeep("inactive") }
            if let taken = run.handOver() {
                kept = taken
                lost = nil
                keepNumber += 1
                state = Status(keptUntil: taken.since + Self.keepSeconds)
                startTimer(keepNumber, after: taken.since + Self.keepSeconds - Monotonic.now)
            } else {
                // Released by the run, or here. Either way a request, not yet a fact.
                voice?.allow(false)
                voice?.unload()
                let retention = result.record.retention
                if retention?.kept == true {
                    // Refused after the record was written. The next record says why.
                    let reason = run.denial ?? "inactive"
                    lost = (reason, nil)
                    requested(reason)
                } else if result.hadModel {
                    requested(retention?.reason ?? "end")
                }
            }
        }
        changed()
    }

    /// Gives up a kept model. Does nothing without one. "user", "choice" or "memory".
    func release(by reason: String) {
        lock.withLock { if kept != nil { release(reason) } }
        changed()
    }

    /// False as soon as the app is not in front, also for a short interruption.
    /// A kept model is released, and a run that ends meanwhile keeps none.
    private func setActive(_ value: Bool, reason: String = "inactive") {
        active.value = value
        lock.withLock { if !value, kept != nil { release(reason) } }
        changed()
    }

    /// Under the lock. The time is exact to about 0.1 s, so that the model does not
    /// stay much longer than promised.
    private func startTimer(_ number: Int, after seconds: Double) {
        endTimer()
        let timer = DispatchSource.makeTimerSource(queue: DispatchQueue.global(qos: .userInitiated))
        timer.schedule(deadline: .now() + max(0, seconds), leeway: .milliseconds(100))
        timer.setEventHandler { [weak self] in self?.expire(number) }
        timer.resume()
        self.timer = timer
    }

    /// Under the lock.
    private func endTimer() {
        timer?.cancel()
        timer = nil
    }

    private func expire(_ number: Int) {
        lock.withLock {
            // A start, a release or a newer model came first.
            guard number == keepNumber, kept != nil else { return }
            release("expired")
        }
        changed()
    }

    /// Under the lock, with a kept model.
    private func release(_ reason: String) {
        if let kept { lost = (reason, Monotonic.now - kept.since) }
        kept = nil
        endTimer()
        voice?.allow(false)
        voice?.unload()
        requested(reason)
    }

    /// Under the lock, after the library was asked to release a model.
    private func requested(_ reason: String) {
        state = Status(release: Release(reason: reason, requestedAt: Monotonic.now, canBeSeen: voice != nil, atRequest: Measure.memory))
        releaseIsRecorded = false
        watchNumber += 1
        if voice != nil { watch(watchNumber, tries: 120) }
    }

    /// Looks four times a second, for at most 30 s.
    private func watch(_ number: Int, tries: Int) {
        DispatchQueue.global(qos: .utility).asyncAfter(deadline: .now() + 0.25) { [weak self] in
            guard let self else { return }
            let again = self.lock.withLock { () -> Bool in
                guard number == self.watchNumber, let release = self.state.release, release.seenAfter == nil else { return false }
                if (self.voice?.status["threadAlive"] as? NSNumber)?.boolValue == false {
                    self.state.release?.seenAfter = Monotonic.now - release.requestedAt
                    self.state.release?.whenSeen = Measure.memory
                    return false
                }
                return tries > 1
            }
            if again { self.watch(number, tries: tries - 1) } else { self.changed() }
        }
    }
}
