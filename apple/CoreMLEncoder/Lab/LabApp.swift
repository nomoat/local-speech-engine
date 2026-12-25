// A manual experiment, not a product. It compares the CPU engine with Core ML on
// one prepared recording. It has no microphone, network or background use.
import SwiftUI
import UIKit

@main
struct LabApp: App {
    var body: some Scene {
        WindowGroup { LabView() }
    }
}

/// A simulator has no Neural Engine, so its numbers only show that the app works.
#if targetEnvironment(simulator)
let isSimulator = true
#else
let isSimulator = false
#endif

/// This build makes one prediction for each group, instead of 25.
let isSinglePrediction = LabRun.backend.hasPrefix("state-")

extension LabRoute {
    static let all: [LabRoute] = [.native, .ANE]
    var key: String { self == .native ? "native" : "ane" }
    var title: String { self == .native ? "Native CPU" : "ANE Allowed" }
}

func phaseTitle(_ phase: String) -> String {
    switch phase {
    case "check": return "File check"
    case "restore": return "Model restore"
    case "compile": return "Compilation"
    case "open": return "Open speech data"
    case "load": return "Model load"
    case "warm-up": return "Warm-up"
    case "measure": return "Real-time transcription"
    case "save": return "Save results"
    default: return "Setup"
    }
}

/// Core ML calls that cannot be interrupted, and can take long on a new device.
func waitsForSystem(_ phase: String) -> Bool { phase == "compile" || phase == "load" }

/// The last stage of the active run, in one small file outside the results. If the
/// process ends during a run, the file stays and the next launch can name the stage.
/// It is written when a stage begins, and on a stop or a move to the background,
/// but never while the audio is measured. It has no transcript and is never a result.
final class Checkpoint: @unchecked Sendable {
    struct Stage: Codable {
        let phase: String
        let at: Date
    }
    struct Record: Codable {
        var schema = 1
        var run = UUID().uuidString
        let identity: [String: String]
        let route: String
        let mode: String // "full", "try-out" or "prepare".
        let folder: String? // Where the report goes. A preparation has none.
        var stages = [Stage(phase: "check", at: Date())]
        var stopRequestedAt: Date?
        var enteredBackgroundAt: Date?
        var outcome: String? // Only for a finished preparation.
    }

    private let folder: URL
    /// All changes in order, so that a late stop cannot bring back a finished record.
    private let queue = DispatchQueue(label: "lab.checkpoint", qos: .userInitiated)
    private var record: Record?

    init(folder: URL) { self.folder = folder }

    /// What an earlier process left behind, from any build. Call it before begin.
    func leftover() -> Record? {
        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .iso8601
        guard let data = try? Data(contentsOf: file("active")), let record = try? decoder.decode(Record.self, from: data),
              record.schema == 1, !record.stages.isEmpty else { return nil }
        return record
    }
    func discardLeftover() { queue.sync { remove() } }

    /// An older leftover becomes interrupted.json, so that a new run does not erase it.
    func begin(_ new: Record) {
        queue.sync {
            move("active", to: "interrupted")
            record = new
            write()
        }
    }

    /// Returns true if this is a new stage. Costs no file access otherwise.
    @discardableResult
    func enter(_ phase: String) -> Bool {
        queue.sync {
            guard let last = record?.stages.last, last.phase != phase else { return false }
            record?.stages.append(Stage(phase: phase, at: Date()))
            write()
            return true
        }
    }

    func stopRequested() {
        queue.async {
            guard self.record != nil, self.record?.stopRequestedAt == nil else { return }
            self.record?.stopRequestedAt = Date()
            self.write()
        }
    }

    /// Waits for the small file, because the system can suspend the app right after this.
    func enteredBackground() {
        queue.sync {
            guard record != nil, record?.enteredBackgroundAt == nil else { return }
            record?.enteredBackgroundAt = Date()
            write()
        }
    }

    /// The record as JSON values, for the report of the run.
    var values: [String: Any] {
        queue.sync { encoded().flatMap { try? JSONSerialization.jsonObject(with: $0) as? [String: Any] } ?? [:] }
    }

    /// The run ended and its report is saved, or the app says why not.
    func end() {
        queue.sync {
            record = nil
            remove()
        }
    }

    /// A preparation has no report, so its record stays as preparation.json.
    func endPreparation(_ outcome: String) {
        queue.sync {
            record?.outcome = outcome
            write()
            record = nil
            move("active", to: "preparation")
        }
    }

    private func file(_ name: String) -> URL { folder.appendingPathComponent(name + ".json") }
    private func move(_ name: String, to other: String) { rename(file(name).path, file(other).path) }
    private func remove() { try? FileManager.default.removeItem(at: file("active")) }

    private func encoded() -> Data? {
        let encoder = JSONEncoder()
        encoder.dateEncodingStrategy = .iso8601
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        return record.flatMap { try? encoder.encode($0) }
    }

    /// Replaces the whole file or nothing. A failure does not stop the run. The file
    /// then names an earlier stage, so the app only calls it the last recorded one.
    private func write() {
        guard let data = encoded() else { return }
        do {
            try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
            try data.write(to: file("partial"))
            let handle = try FileHandle(forWritingTo: file("partial"))
            defer { try? handle.close() }
            try handle.synchronize()
            move("partial", to: "active")
        } catch {
            try? FileManager.default.removeItem(at: file("partial"))
        }
    }
}

/// A saved report. Only valid ones are ever loaded.
struct Report {
    let values: [String: Any]
    var pass: [String: Any] { (benchmark["passes"] as? [[String: Any]])?.first ?? [:] }
    var benchmark: [String: Any] { values["benchmark"] as? [String: Any] ?? [:] }
    var text: String { (pass["finals"] as? [[String: Any]] ?? []).compactMap { $0["text"] as? String }.joined(separator: "\n") }

    func number(_ path: String...) -> Double? {
        var value: Any? = values
        for key in path { value = (value as? [String: Any])?[key] }
        return (value as? NSNumber)?.doubleValue
    }
    func passNumber(_ keys: String...) -> Double? {
        var value: Any? = pass
        for key in keys { value = (value as? [String: Any])?[key] }
        return (value as? NSNumber)?.doubleValue
    }
    /// Conditions that make a run hard to compare.
    var disturbed: Bool {
        ["environmentAtStart", "environmentAtEnd"].contains { key in
            let state = values[key] as? [String: Any]
            return state?["lowPowerMode"] as? Bool == true || ["serious", "critical"].contains(state?["thermalState"] as? String)
        }
    }
}

/// Results are one folder for each comparison, with one file for each route.
struct ResultStore {
    let root: URL
    /// Results from another build, input or system never share a comparison.
    let identity: [String: String]

    struct Session {
        let folder: URL
        var reports: [String: Report] = [:]
        var remaining: [LabRoute] { LabRoute.all.filter { reports[$0.key] == nil } }

        /// The routes in the order they ran. The start times sort as text.
        var order: [LabRoute] {
            let started = { (route: LabRoute) in reports[route.key]?.values["startedAt"] as? String ?? "" }
            return LabRoute.all.filter { reports[$0.key] != nil }.sorted { started($0) < started($1) }
        }

        /// Change of the app's CPU time in percent, on a real device only.
        var cpuChange: Int? {
            guard !isSimulator, let native = reports[LabRoute.native.key]?.passNumber("processCPUMs"), native > 0,
                  let candidate = reports[LabRoute.ANE.key]?.passNumber("processCPUMs") else { return nil }
            return Int(((candidate / native - 1) * 100).rounded())
        }
    }

    /// Every comparison with at least one valid run, the newest first.
    func sessions() -> [Session] {
        let folders = (try? FileManager.default.contentsOfDirectory(at: root, includingPropertiesForKeys: nil)) ?? []
        return folders.sorted { $0.lastPathComponent > $1.lastPathComponent }.map(session).filter { !$0.reports.isEmpty }
    }

    /// One comparison with the valid runs that are really saved.
    func session(in folder: URL) -> Session {
        var session = Session(folder: folder)
        for route in LabRoute.all { session.reports[route.key] = load(folder.appendingPathComponent(route.key + ".json"), route) }
        return session
    }

    func newSession() -> Session { Session(folder: root.appendingPathComponent(Self.stamp())) }

    /// Writes one complete file or none. Valid results are never replaced.
    func save(_ values: [String: Any], route: LabRoute, in folder: URL) throws {
        let valid = values["valid"] as? Bool == true
        let full = values["mode"] as? String == "full"
        let name = valid && full ? route.key : "\(valid ? "try-out" : "invalid")-\(Self.stamp())-\(route.key)"
        guard JSONSerialization.isValidJSONObject(values) else { throw CocoaError(.fileWriteUnknown) }
        let data = try JSONSerialization.data(withJSONObject: values, options: [.prettyPrinted, .sortedKeys])
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        let target = folder.appendingPathComponent(name + ".json")
        let partial = folder.appendingPathComponent(".partial-" + UUID().uuidString)
        do {
            try data.write(to: partial)
            try FileManager.default.moveItem(at: partial, to: target) // Fails if the target exists.
        } catch {
            try? FileManager.default.removeItem(at: partial)
            throw error
        }
    }

    /// Whether a report of this run is saved, valid or not.
    func hasReport(of run: String, in folder: String) -> Bool {
        let files = (try? FileManager.default.contentsOfDirectory(at: root.appendingPathComponent(folder), includingPropertiesForKeys: nil)) ?? []
        return files.contains { url in
            guard url.pathExtension == "json", let data = try? Data(contentsOf: url),
                  let values = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any] else { return false }
            return (values["checkpoint"] as? [String: Any])?["run"] as? String == run
        }
    }

    private func load(_ url: URL, _ route: LabRoute) -> Report? {
        guard let data = try? Data(contentsOf: url),
              let values = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any],
              values["valid"] as? Bool == true, values["mode"] as? String == "full", values["route"] as? String == route.key,
              identity.allSatisfy({ values[$0.key] as? String == $0.value })
        else { return nil }
        return Report(values: values)
    }

    private static func stamp() -> String {
        let format = DateFormatter()
        format.locale = Locale(identifier: "en_US_POSIX")
        format.timeZone = TimeZone(identifier: "UTC")
        format.dateFormat = "yyyyMMdd-HHmmss-SSS"
        return format.string(from: Date())
    }
}

@MainActor
final class Lab: ObservableObject {
    struct Progress {
        var step: String // For example "2/2 ANE Allowed".
        var phase: String
        var fraction: Double? // Only if the real share is known.
        var started: Date // Of this phase.
        var title: String { "\(step) · \(phaseTitle(phase))" }
    }
    struct Message {
        var text: String
        var detail: String? // Technical, in English.
    }
    @Published private(set) var progress: Progress?
    @Published private(set) var stopping = false
    @Published private(set) var session: ResultStore.Session?
    @Published private(set) var earlier: [ResultStore.Session] = []
    @Published private(set) var missing: [String] = []
    @Published private(set) var message: Message?
    /// The last run did not count, and the results on screen are from an earlier comparison.
    @Published private(set) var showsEarlierResults = false
    /// An earlier process of this same build ended during this run.
    @Published private(set) var interrupted: Checkpoint.Record?

    let configured: Bool
    private let input: URL
    private let cache: URL
    private let audioSHA256: String
    private let supplementSHA256: String
    private let commit: String
    private let store: ResultStore
    private let checkpoint: Checkpoint
    private let queue = DispatchQueue(label: "lab", qos: .userInitiated)
    private var run: LabRun?
    private var leftApp = false
    private var idleTimerWasDisabled = false

    init() {
        let info = Bundle.main.infoDictionary ?? [:]
        audioSHA256 = info["LabAudioSHA256"] as? String ?? ""
        supplementSHA256 = info["LabSupplementSHA256"] as? String ?? ""
        commit = info["LabCommit"] as? String ?? ""
        configured = audioSHA256.count == 64 && supplementSHA256.count == 64 && !commit.isEmpty
        let caches = FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask)[0]
        input = caches.appendingPathComponent("BenchWeights")
        cache = caches.appendingPathComponent("CoreMLLab")
        let support = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
        checkpoint = Checkpoint(folder: support.appendingPathComponent("LabCheckpoint"))
        store = ResultStore(
            root: support.appendingPathComponent("LabResults"),
            identity: ["audioSHA256": audioSHA256, "supplementSHA256": supplementSHA256, "commit": commit,
                       "backend": LabRun.backend,
                       "system": ProcessInfo.processInfo.operatingSystemVersionString])
        refresh()
        if let last = checkpoint.leftover() {
            // The process can also end after the report was saved. That run is complete.
            if last.outcome != nil || last.folder.map({ store.hasReport(of: last.run, in: $0) }) ?? false {
                checkpoint.discardLeftover()
            } else if last.identity == store.identity {
                interrupted = last
            }
        }
    }

    var running: Bool { run != nil }
    var ready: Bool { configured && missing.isEmpty && !running }
    var canContinue: Bool { session.map { !$0.remaining.isEmpty } ?? false }
    var compareTitle: String { canContinue ? "Resume Comparison" : session == nil ? "Start Comparison" : "Run Again" }

    /// What a stop is still waiting for.
    var stopNote: String? {
        guard stopping, let progress else { return nil }
        return (leftApp ? "The app went into the background. This run will be discarded." : "Stop requested.")
            + (waitsForSystem(progress.phase) ? " Waiting for the current system call to finish." : "")
    }

    func refresh() {
        guard !running else { return }
        missing = newRun().missingFiles
        let sessions = store.sessions()
        session = sessions.first
        earlier = Array(sessions.dropFirst().filter { $0.cpuChange != nil }.prefix(5))
    }

    /// Continues an unfinished comparison, or starts a new one.
    func compare() { start(canContinue ? session!.remaining : LabRoute.all) }
    /// Always two new runs, in the other order. Earlier results stay.
    func compareReversed() { start(LabRoute.all.reversed()) }
    func measure(_ route: LabRoute) { start([route]) }
    func tryOut() { start(LabRoute.all, tryOut: true) }

    func stop() {
        guard running, !stopping else { return }
        stopping = true
        run?.cancel()
        checkpoint.stopRequested()
    }

    func enteredBackground() {
        guard running else { return }
        leftApp = true
        stopping = true
        run?.cancel()
        checkpoint.enteredBackground()
    }

    private func newRun() -> LabRun {
        LabRun(input: input.path, cache: cache.path, audioSHA256: audioSHA256, supplementSHA256: supplementSHA256)
    }

    private func begin(_ step: String) -> LabRun? {
        refresh()
        guard ready else { return nil }
        let run = newRun()
        self.run = run
        stopping = false
        leftApp = false
        message = nil
        showsEarlierResults = false
        interrupted = nil
        idleTimerWasDisabled = UIApplication.shared.isIdleTimerDisabled
        UIApplication.shared.isIdleTimerDisabled = true
        progress = Progress(step: step, phase: "check", started: Date())
        return run
    }

    private func end() {
        UIApplication.shared.isIdleTimerDisabled = idleTimerWasDisabled
        run = nil
        progress = nil
        stopping = false
        refresh()
    }

    /// Only the first part of an ANE run. Loads the model once, and measures nothing.
    func prepareModels() {
        let step = "Prepare ANE Model"
        guard let run = begin(step) else { return }
        let checkpoint = checkpoint, identity = store.identity
        queue.async {
            checkpoint.begin(.init(identity: identity, route: LabRoute.ANE.key, mode: "prepare", folder: nil))
            let result = run.prepareModels { phase, fraction in self.report(step, phase, fraction) }
            let completed = result["completed"] as? Bool == true, cancelled = result["cancelled"] as? Bool == true
            let phase = result["failedPhase"] as? String ?? "", error = result["error"] as? String ?? "unknown error"
            checkpoint.endPreparation(completed ? "completed" : cancelled ? "cancelled" : "failed in \(phase): \(error)")
            DispatchQueue.main.async {
                MainActor.assumeIsolated {
                    if completed {
                        self.message = Message(text: "The ANE model loaded successfully. No measurement was taken. The system may repeat setup next time.")
                    } else if cancelled {
                        self.message = Message(text: (self.leftApp ? "The app went into the background. " : "Stopped. ") + "Setup did not finish. Saved results are unchanged.")
                    } else {
                        self.message = Message(text: Self.advice(phase: phase, error: error), detail: "\(phase): \(error)")
                    }
                    self.end()
                }
            }
        }
    }

    private func start(_ routes: [LabRoute], tryOut: Bool = false) {
        let step = { (index: Int) in "\(index + 1)/\(routes.count) \(routes[index].title)" }
        guard let run = begin(step(0)) else { return }
        // A route that this comparison already has belongs to a new one.
        let target: ResultStore.Session
        if !tryOut, let session, routes.allSatisfy({ session.reports[$0.key] == nil }) {
            target = session
        } else {
            target = store.newSession()
        }
        let folder = tryOut ? store.root.appendingPathComponent("try-out") : target.folder
        let store = store, commit = commit, checkpoint = checkpoint

        queue.async {
            var failure: [String: Any]?
            var saveError: Error?
            for (index, route) in routes.enumerated() {
                checkpoint.begin(.init(identity: store.identity, route: route.key, mode: tryOut ? "try-out" : "full", folder: folder.lastPathComponent))
                var report = run.measure(route, onlyTryOut: tryOut) { phase, fraction in self.report(step(index), phase, fraction) }
                report["commit"] = commit
                checkpoint.enter("save")
                report["checkpoint"] = checkpoint.values
                do { try store.save(report, route: route, in: folder) } catch { saveError = error }
                checkpoint.end()
                if report["valid"] as? Bool != true { failure = report }
                if failure != nil || saveError != nil { break }
            }
            DispatchQueue.main.async {
                MainActor.assumeIsolated {
                    self.finish(failure: failure, saveError: saveError, tryOut: tryOut, folder: folder)
                }
            }
        }
    }

    /// On the queue of the run. A new stage is on disk before its work begins.
    nonisolated private func report(_ step: String, _ phase: String, _ fraction: Double) {
        let isNew = checkpoint.enter(phase), now = Date()
        let update: @Sendable () -> Void = { MainActor.assumeIsolated { self.show(step, phase, fraction, now) } }
        // Take the running clock off the screen before the measured audio starts.
        if isNew && phase == "measure" { DispatchQueue.main.sync(execute: update) } else { DispatchQueue.main.async(execute: update) }
    }

    private func show(_ step: String, _ phase: String, _ fraction: Double, _ now: Date) {
        guard running else { return }
        let same = progress?.step == step && progress?.phase == phase
        // A phase that never gets past 0 is one call, or does not know its share.
        let known = phase == "measure" || phase == "restore" || fraction > 0
        progress = Progress(step: step, phase: phase, fraction: known ? min(max(fraction, 0), 1) : nil,
                            started: same ? progress?.started ?? now : now)
    }

    private func finish(failure: [String: Any]?, saveError: Error?, tryOut: Bool, folder: URL) {
        if let failure, failure["cancelled"] as? Bool == true {
            message = Message(text: (leftApp ? "The app went into the background. This run was discarded." : "Stopped. This run was discarded.") + " Completed results are still available.")
        } else if let failure {
            let phase = failure["failedPhase"] as? String ?? "", error = failure["error"] as? String ?? "unknown error"
            // Only a problem of the candidate, so a CPU result of this same comparison still counts.
            let kept = isSinglePrediction && !tryOut && failure["route"] as? String == LabRoute.ANE.key
                && store.session(in: folder).reports[LabRoute.native.key] != nil ? "The native CPU result is still available. " : ""
            message = Message(text: "Run discarded. " + kept + Self.advice(phase: phase, error: error), detail: "\(phase): \(error)")
        } else if let saveError {
            message = Message(text: "Could not save this run. Check available storage and try again.", detail: saveError.localizedDescription)
        } else if tryOut {
            message = Message(text: "Both routes transcribed 10 seconds. Trial runs are excluded from comparisons.")
        }
        end()
        // By name, because the same folder can have more than one URL.
        showsEarlierResults = isSinglePrediction && (failure != nil || saveError != nil)
            && session.map { $0.folder.lastPathComponent != folder.lastPathComponent } ?? false
    }

    /// What to do next. The original reason is shown separately.
    private static func advice(phase: String, error: String) -> String {
        if error.contains("PCM") || error.contains("input.pcm") || error.contains("no text") {
            return "Invalid recording. Copy input.pcm again."
        }
        if error.contains("supplement") { return "Invalid supplement. Copy encoder.supplement again." }
        if error.contains("data file") || phase == "open" { return "Missing or damaged speech data. Copy all eight data files again." }
        if error.contains("longer than the Core ML state") { return "This model supports utterances of up to 32 seconds. Choose another recording." }
        switch phase {
        case "check", "restore", "compile": return "Model setup failed. Free about 400 MB and try again."
        case "load": return "The model failed to load. Try again to repeat setup."
        default: return "Transcription stopped early. Reopen the app and try again."
        }
    }
}

struct LabView: View {
    @StateObject private var lab = Lab()

    var body: some View {
        NavigationStack {
            ScrollViewReader { scroll in
                List {
                    // First, so that it is on screen also with large text.
                    if let progress = lab.progress { running(progress) }
                    if let last = lab.interrupted { interruption(last) }
                    introduction
                    if lab.progress == nil { actions }
                    if let message = lab.message {
                        Section {
                            Text(message.text)
                            if let detail = message.detail {
                                DisclosureGroup("Technical Details") { Text(detail).font(.footnote.monospaced()).textSelection(.enabled) }
                            }
                        }
                    }
                    if let session = lab.session { ResultView(session: session, isEarlier: lab.showsEarlierResults) }
                    if !lab.earlier.isEmpty { EarlierView(sessions: lab.earlier) }
                }
                .onChange(of: lab.progress != nil) { _, running in
                    if running { scroll.scrollTo(Self.progressRow, anchor: .top) }
                }
            }
            .navigationTitle(isSinglePrediction ? "Single-Prediction Comparison" : "ANE Transcription Comparison")
            .toolbar {
                if !lab.running {
                    Menu("More", systemImage: "ellipsis.circle") {
                        Button("Reverse Order (ANE Allowed First)") { lab.compareReversed() }
                        ForEach(LabRoute.all, id: \.key) { route in
                            Button("Run \(route.title) Only") { lab.measure(route) }
                        }
                        Button("Prepare ANE Model Only") { lab.prepareModels() }
                        Button("Trial Run (10 Seconds per Route)") { lab.tryOut() }
                    }
                    .disabled(!lab.ready)
                }
            }
        }
        .onReceive(NotificationCenter.default.publisher(for: UIApplication.didEnterBackgroundNotification)) { _ in lab.enteredBackground() }
        .onReceive(NotificationCenter.default.publisher(for: UIApplication.willEnterForegroundNotification)) { _ in lab.refresh() }
    }

    private static let progressRow = "progress"

    private var version: String {
        let info = Bundle.main.infoDictionary ?? [:]
        let text = { (key: String) in info[key] as? String ?? "" }
        return "Version \(text("CFBundleShortVersionString")) (\(text("CFBundleVersion"))), commit \(text("LabCommit").prefix(7))"
            + (text("LabCommit").hasSuffix("-modified") ? " (modified)" : "")
    }

    private var introduction: some View {
        Section {
            Text("The same recording runs twice in real time, first on the CPU, then with the Apple Neural Engine (ANE) allowed. Allow about three minutes plus initial model setup.")
            Text("Keep the app in the foreground. Switching away discards the current run.")
                .foregroundStyle(.secondary)
            if isSinglePrediction {
                Text("This build makes one prediction every 160 ms. The segmenter limits each utterance to 30 seconds.")
                    .foregroundStyle(.secondary)
            }
            if isSimulator {
                Label("The simulator has no ANE. Use it to check the workflow only.", systemImage: "info.circle")
            }
            if ProcessInfo.processInfo.isLowPowerModeEnabled {
                Label("Low Power Mode may slow this run.", systemImage: "battery.25")
            }
        } footer: {
            Text(version)
        }
    }

    @ViewBuilder private var actions: some View {
        if !lab.configured {
            Section { Label("Missing configuration. Rebuild the app.", systemImage: "exclamationmark.triangle") }
        } else if !lab.missing.isEmpty {
            Section("Missing files or incorrect sizes") {
                ForEach(lab.missing, id: \.self) { Text($0).font(.callout.monospaced()) }
                Button("Check Again") { lab.refresh() }
            }
        } else {
            Section {
                Button(action: lab.compare) {
                    Text(lab.compareTitle)
                        .frame(maxWidth: .infinity)
                }
                .buttonStyle(.borderedProminent)
                .controlSize(.large)
                .listRowInsets(EdgeInsets())
                .listRowBackground(Color.clear)
            }
        }
    }

    private func running(_ progress: Lab.Progress) -> some View {
        Section {
            VStack(alignment: .leading, spacing: 8) {
                if let fraction = progress.fraction {
                    ProgressView(value: fraction) { Text(progress.title) }
                } else {
                    HStack(spacing: 12) {
                        ProgressView().id(progress.title) // A reused row can lose its animation.
                        Text(progress.title)
                    }
                }
                // The system draws this clock. The recording has real progress instead.
                if progress.phase != "measure" {
                    Text("Elapsed \(progress.started, style: .timer)")
                        .font(.subheadline.monospacedDigit())
                        .foregroundStyle(.secondary)
                }
            }
            .accessibilityElement(children: .combine)
            .accessibilityAddTraits(.updatesFrequently)
            .id(Self.progressRow)
            if let note = lab.stopNote {
                Text(note)
            } else if waitsForSystem(progress.phase) {
                Text("Initial setup time varies by device. Keep the app in the foreground and the screen unlocked.")
            }
            Button(lab.stopping ? "Stopping…" : "Stop", role: .destructive) { lab.stop() }
                .disabled(lab.stopping)
        }
    }
}

extension LabView {
    /// Says only what was recorded. Why the process ended is not known.
    private func interruption(_ last: Checkpoint.Record) -> some View {
        Section("Last Run Interrupted") {
            Text(Self.describe(last))
            if lab.ready { Text(advice(last)) }
        }
    }

    private static func describe(_ last: Checkpoint.Record) -> String {
        let route = LabRoute.all.first { $0.key == last.route }?.title ?? last.route
        let name = last.mode == "prepare" ? "Model setup" : last.mode == "try-out" ? "Trial run (\(route))" : "The \(route) run"
        guard let stage = last.stages.last else { return "" }
        let after = { (event: Date) in
            event < stage.at ? "" : "After \(Int(event.timeIntervalSince(stage.at))) s in this stage, "
        }
        var text = "\(name) stopped during “\(phaseTitle(stage.phase))”. "
        if let event = last.stopRequestedAt { text += after(event) + "Stop was tapped. " }
        if let event = last.enteredBackgroundAt { text += after(event) + "the app went into the background. " }
        if last.stopRequestedAt == nil && last.enteredBackgroundAt == nil { text += "No stop or background event was recorded. The cause is unknown. " }
        return text + (last.mode == "prepare" ? "Saved results are unchanged." : "No result for this run. Saved results are unchanged.")
    }

    private func advice(_ last: Checkpoint.Record) -> String {
        let again: String
        switch last.mode {
        case "prepare": again = "To retry, choose More → Prepare ANE Model Only. "
        case "try-out": again = "Choose More to retry the trial run. "
        default: again = "Tap “\(lab.compareTitle)” to try again. "
        }
        guard let phase = last.stages.last?.phase, waitsForSystem(phase) else { return again }
        return again + "This may take a while. Keep the app in the foreground and the screen unlocked." + (last.mode == "prepare" ? "" : " You can also choose More → Prepare ANE Model Only first.")
    }
}

struct ResultView: View {
    let session: ResultStore.Session
    let isEarlier: Bool

    private struct Row: Identifiable {
        let id: String
        let value: (Report) -> String
    }
    private let rows = [
        Row(id: "App CPU (% of one core)") { Self.format($0.passNumber("processCPUPercentOfAudio"), 1, "%") },
        Row(id: "First text") { Self.format($0.passNumber("firstTextMs"), 0, " ms") },
        Row(id: "Finalization") { Self.format($0.passNumber("finishMs"), 0, " ms") },
        Row(id: "Peak lag") { Self.format($0.passNumber("worstLagMs"), 0, " ms") },
        Row(id: "Peak app memory") { Self.format($0.passNumber("sampledMemory", "footprintMaxMiB"), 0, " MiB") },
        Row(id: "Neural memory outside the app footprint") { Self.format($0.passNumber("sampledMemory", "neuralOutsideFootprintMaxMiB"), 0, " MiB") },
        Row(id: "Model load") { report in
            guard let open = report.number("benchmark", "openMs") else { return "–" }
            return Self.format(open + (report.number("benchmark", "load", "wallMs") ?? 0), 0, " ms")
        },
        Row(id: "Warm-up") { Self.format($0.number("benchmark", "warmUp", "wallMs"), 0, " ms") },
    ]

    var body: some View {
        Section {
            if let summary { Text(summary).font(.headline) }
            ForEach(rows) { row in
                VStack(alignment: .leading, spacing: 4) {
                    Text(row.id).font(.subheadline).foregroundStyle(.secondary)
                    ForEach(LabRoute.all, id: \.key) { route in
                        LabeledContent(route.title, value: session.reports[route.key].map(row.value) ?? "No result")
                    }
                }
                .accessibilityElement(children: .combine)
            }
        } header: {
            Text(isEarlier ? "Last Saved Comparison" : "Results")
        } footer: {
            VStack(alignment: .leading, spacing: 6) {
                if session.reports.values.contains(where: \.disturbed) {
                    Text("Heat or Low Power Mode may have affected these results.")
                }
                if session.order.count == 2 {
                    Text("\(isEarlier ? "The saved comparison" : "This comparison") ran \(session.order[0].title) first and \(session.order[1].title) second. Use More to reverse the order.")
                }
                Text("App CPU excludes system services. Lower CPU time does not establish lower energy use. The system decides which operations use the ANE.")
            }
        }
        Section("Transcription") {
            if let difference { Text(difference) }
            ForEach(LabRoute.all, id: \.key) { route in
                if let report = session.reports[route.key] {
                    DisclosureGroup(route.title) { Text(report.text).textSelection(.enabled) }
                }
            }
        }
    }

    private var summary: String? {
        guard let change = session.cpuChange else { return nil }
        return change == 0 ? "Both routes used about the same CPU time" : "With ANE allowed, the app used \(abs(change))% \(change < 0 ? "less" : "more") CPU time"
    }

    private var difference: String? {
        guard let a = session.reports[LabRoute.native.key]?.text, let b = session.reports[LabRoute.ANE.key]?.text else { return nil }
        let count = Self.distance(Array(a), Array(b))
        return count == 0 ? "The transcripts match" : "The transcripts differ by \(count) characters. The CPU transcript has \(a.count)."
    }

    private static func format(_ value: Double?, _ digits: Int, _ unit: String) -> String {
        guard let value, value >= 0 else { return "–" }
        return value.formatted(.number.precision(.fractionLength(digits)).grouping(.never)) + unit
    }

    private static func distance(_ a: [Character], _ b: [Character]) -> Int {
        var row = Array(0...b.count)
        for (i, x) in a.enumerated() {
            var previous = row[0]
            row[0] = i + 1
            for (j, y) in b.enumerated() {
                let next = min(row[j + 1] + 1, row[j] + 1, previous + (x == y ? 0 : 1))
                previous = row[j + 1]
                row[j + 1] = next
            }
        }
        return row[b.count]
    }
}

/// One line for each older comparison, so that both orders can be compared.
struct EarlierView: View {
    let sessions: [ResultStore.Session]

    var body: some View {
        Section("Earlier Comparisons (CPU Time with ANE Allowed)") {
            ForEach(sessions, id: \.folder) { session in
                let change = session.cpuChange ?? 0
                LabeledContent("First route · \(session.order.first?.title ?? "")", value: change == 0 ? "About the same" : "\(abs(change))% \(change < 0 ? "less" : "more")")
            }
        }
    }
}
