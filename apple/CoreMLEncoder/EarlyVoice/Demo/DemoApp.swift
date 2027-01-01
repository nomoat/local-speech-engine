// A manual test, not a product. It plays one fixed recording through the CPU
// engine at its real speed, while Core ML is prepared, and shows what happens. A
// person can choose that the model stays loaded for 20 s after a run. No
// microphone, sound, network or background use. The rules are in DemoRun.swift,
// which the Mac tool uses too.
import LocalSpeechTrial
import SwiftUI
import UIKit

@main
struct DemoApp: App {
    var body: some Scene { WindowGroup { DemoView() } }
}

@MainActor
final class Demo: ObservableObject {
    @Published private(set) var record: Record? // Of this run, or else the last one.
    @Published private(set) var isRunning = false
    @Published private(set) var isStopping = false
    @Published private(set) var missing: [String] = []
    @Published private(set) var hasSupplement = true
    @Published private(set) var saveFailed = false
    /// The record on screen is from an earlier launch.
    @Published private(set) var isEarlier = false
    /// The last launch left a record that cannot be read, so the one on screen is older.
    @Published private(set) var leftUnreadable = false
    /// Leave the model loaded for a short time after a run that went well. Off at
    /// each launch, and never saved.
    @Published var keep = false { didSet { if !keep { session.release(by: "choice") } } }
    @Published private(set) var model = DemoSession.Status()
    /// The runs of this launch that ended, newest first.
    @Published private(set) var history: [Record] = []

    let identity: [String: String]
    let configured: Bool
    private let input: Input
    private let store: Store
    private var run: DemoRun?
    private var session: DemoSession! // Set once, at the end of init.
    private var idleTimerWasDisabled = false

    init() {
        let build = Bundle.main.object(forInfoDictionaryKey: "EarlyVoiceDemo") as? [String: String] ?? [:]
        var system = utsname()
        uname(&system)
        let machine = withUnsafeBytes(of: &system.machine) { String(decoding: $0.prefix { $0 != 0 }, as: UTF8.self) }
        #if targetEnvironment(simulator)
        let device = "simulator"
        #else
        let device = machine
        #endif
        identity = build.merging(["device": device, "system": ProcessInfo.processInfo.operatingSystemVersionString]) { $1 }
        configured = build["audioSHA256"]?.count == 64 && build["supplementSHA256"]?.count == 64
        let caches = FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask)[0]
        input = Input(data: caches.appendingPathComponent("BenchWeights"), cache: caches,
                      audioSHA256: build["audioSHA256"] ?? "", supplementSHA256: build["supplementSHA256"] ?? "")
        let support = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
        store = Store(folder: support.appendingPathComponent("EarlyVoiceDemo"))
        (record, leftUnreadable) = store.recover()
        isEarlier = record != nil
        session = DemoSession(input: input, store: store) { [weak self] in
            DispatchQueue.main.async { MainActor.assumeIsolated { self?.showModel() } }
        }
        refresh()
    }

    private func showModel() { model = session.status }

    func refresh() {
        guard !isRunning else { return }
        missing = input.missing
        hasSupplement = input.hasSupplement
    }

    func start(accelerated: Bool) {
        let tapped = Monotonic.now // Before anything else, for the time from the tap.
        refresh()
        guard !isRunning, configured, missing.isEmpty, UIApplication.shared.applicationState == .active else { return }
        session.becameActive()
        // A new record for each run. Nothing of the last one is in it.
        let first = Record(identity: identity, accelerated: accelerated)
        // Reads the state when it is drawn, so an old one never replaces a stop.
        let run = session.start(record: first, keep: keep && accelerated, tapped: tapped) { [weak self] in
            DispatchQueue.main.async { MainActor.assumeIsolated { self?.show() } }
        }
        self.run = run
        record = run.current
        isRunning = true
        isStopping = false
        saveFailed = false
        isEarlier = false
        leftUnreadable = false
        idleTimerWasDisabled = UIApplication.shared.isIdleTimerDisabled
        UIApplication.shared.isIdleTimerDisabled = true
        Task {
            let result = await Task.detached(priority: .userInitiated) { await run.perform() }.value
            // Takes the model only if nothing refused it while the run closed.
            session.finish(run, result)
            record = run.current
            history.insert(run.current, at: 0)
            showModel()
            saveFailed = !result.saved
            self.run = nil
            isRunning = false
            isStopping = false
            UIApplication.shared.isIdleTimerDisabled = idleTimerWasDisabled
        }
    }

    private func show() { if let run { record = run.current } }

    private func change(_ body: (DemoRun) -> Void) {
        guard let run else { return }
        body(run)
        show()
    }
    func useCPU() { change { $0.turnOff(.user) } }
    func useCoreML() { change { $0.turnOn() } }
    func memoryWarning() {
        session.memoryWarning(run)
        show()
    }
    func releaseModel() { session.release(by: "user") }
    func stop() {
        change { $0.stop(.stopped) }
        isStopping = isRunning
    }

    func enteredBackground() {
        session.enteredBackground(run)
        show()
        isStopping = isRunning
    }

    func resignedActive() {
        session.resignedActive(run)
        show()
    }

    func becameActive() {
        session.becameActive()
        refresh()
    }
}

struct DemoView: View {
    @StateObject private var demo = Demo()

    var body: some View {
        NavigationStack {
            List {
                if demo.isRunning { controls } else {
                    introduction
                    if demo.configured, demo.missing.isEmpty { modelChoice }
                }
                if demo.leftUnreadable {
                    Section { Text("The last interrupted record was unreadable and was saved separately. Any results below are from an earlier run.") }
                }
                if let record = demo.record {
                    RecordView(record: record, isRunning: demo.isRunning, saveFailed: demo.saveFailed, isEarlier: demo.isEarlier,
                               isOtherBuild: record.identity != demo.identity)
                }
                if demo.history.count > 1 {
                    Section("Runs This Session") {
                        ForEach(Array(demo.history.enumerated()), id: \.element.run) { index, record in
                            Text("Run \(demo.history.count - index) · \(RecordView.kind(record)), \(RecordView.outcome(record)). Tap to first text \(RecordView.optional(record.timing?.tapToFirstText)), audio to first text \(RecordView.optional(record.firstTextAt))")
                                .font(.subheadline)
                        }
                    }
                }
                Section {} footer: { Text(limits) }
            }
            .navigationTitle("Local ASR Lab")
            .navigationBarTitleDisplayMode(.inline)
        }
        .onReceive(NotificationCenter.default.publisher(for: UIApplication.didEnterBackgroundNotification)) { _ in demo.enteredBackground() }
        .onReceive(NotificationCenter.default.publisher(for: UIApplication.didReceiveMemoryWarningNotification)) { _ in demo.memoryWarning() }
        .onReceive(NotificationCenter.default.publisher(for: UIApplication.willResignActiveNotification)) { _ in demo.resignedActive() }
        .onReceive(NotificationCenter.default.publisher(for: UIApplication.didBecomeActiveNotification)) { _ in demo.becameActive() }
    }

    private var limits: String {
        let part = { (key: String) in String((demo.identity[key] ?? "").prefix(7)) }
        return "This app uses a fixed recording and leaves the microphone and Impo alone. It saves timings and counts without saving text. The system chooses the hardware. This run does not compare CPU and Neural Engine performance.\nLibrary \(part("libraryRevision")), app \(part("commit"))"
            + ((demo.identity["commit"] ?? "").hasSuffix("-modified") ? " (modified)" : "")
    }

    @ViewBuilder private var introduction: some View {
        if !demo.configured {
            Section { Label("Missing configuration. Rebuild the app.", systemImage: "exclamationmark.triangle") }
        } else if !demo.missing.isEmpty {
            Section("Missing files or incorrect sizes") {
                ForEach(demo.missing, id: \.self) { Text($0).font(.callout.monospaced()) }
                Button("Check Again") { demo.refresh() }
            }
        } else {
            Section {
                Text("The CPU transcribes a recording in real time while Core ML loads. Once ready, Core ML takes over at the next utterance.")
                Button { demo.start(accelerated: true) } label: { Text("Start").frame(maxWidth: .infinity) }
                    .buttonStyle(.borderedProminent)
                    .controlSize(.large)
                Button("Run on CPU Only") { demo.start(accelerated: false) }
                if !demo.hasSupplement {
                    Label("Missing encoder.supplement. CPU transcription remains available.", systemImage: "info.circle")
                }
            } footer: {
                Text("Playback is silent. Keep the app in the foreground or the run will stop. An interruption such as a call or Control Center switches to CPU. You can allow Core ML again on return.")
            }
        }
    }

    @ViewBuilder private var modelChoice: some View {
        Section {
            Toggle("Keep Model for 20 Seconds", isOn: $demo.keep)
            if let until = demo.model.keptUntil {
                TimelineView(.periodic(from: .now, by: 1)) { _ in
                    Text("The model will be released in about \(max(0, Int((until - Monotonic.now).rounded(.up)))) s. Tap Start before then to try to reuse it.")
                }
                Button("Release Now") { demo.releaseModel() }
            } else if let release = demo.model.release {
                Text(Self.release(release)).font(.subheadline)
            }
        } footer: {
            Text("Off by default for each session. Keeping the model uses memory. Runs start manually. The app releases the model after 20 seconds, on backgrounding, interruption or memory pressure, or when you choose CPU only or turn this off. Only a complete, error-free run with a ready model can keep it.")
        }
    }

    /// A request, the end of the model thread and the memory are three things. The
    /// app sees the first two, and only reads the footprint for the third.
    private static func release(_ release: DemoSession.Release) -> String {
        let why = RecordView.why(release.reason)
        guard let seenAfter = release.seenAfter else {
            return release.canBeSeen ? "Release requested (\(why)). The model thread has yet to finish. If you start now, the CPU will go first."
                : "Release requested (\(why)). The model thread was no longer monitored, so its end time is unknown."
        }
        let footprint = { (value: Record.Memory?) in value.map { String(format: "%.0f MiB", $0.footprintMiB) } ?? "Unavailable" }
        return "Model thread finished (\(why)). Observed \(String(format: "%.1f", seenAfter)) s after the request. Footprint changed from \(footprint(release.atRequest)) to \(footprint(release.whenSeen)). The system decides when to reclaim memory."
    }

    @ViewBuilder private var controls: some View {
        if let record = demo.record {
            Section {
                if record.phase == "opening" || demo.isStopping || record.phase == "closing" {
                    HStack(spacing: 12) {
                        ProgressView()
                        Text(demo.isStopping ? "Stopping…" : record.phase == "closing" ? "Finishing…" : "Checking files…")
                    }
                } else {
                    ProgressView(value: min(record.queuedSeconds / record.audioSeconds, 1)) {
                        Text("Audio \(Int(record.queuedSeconds)) / \(Int(record.audioSeconds.rounded(.up))) s").monospacedDigit()
                    }
                    if record.accelerated {
                        if record.off == nil {
                            Button("Switch to CPU") { demo.useCPU() }
                        } else {
                            Button("Allow Core ML Again") { demo.useCoreML() }
                        }
                    }
                }
                Button("Stop", role: .destructive) { demo.stop() }.disabled(demo.isStopping || record.phase == "closing")
            }
        }
    }
}

struct RecordView: View {
    let record: Record
    let isRunning: Bool
    let saveFailed: Bool
    let isEarlier: Bool, isOtherBuild: Bool

    var body: some View {
        Section(isRunning ? "Current Run" : isEarlier ? "Previous Results" : "Latest Results") {
            if isEarlier {
                Text(record.startedAt.formatted(date: .abbreviated, time: .shortened) + (isOtherBuild ? " · different build or OS" : ""))
                    .font(.subheadline).foregroundStyle(.secondary)
            }
            if !isRunning {
                Text(summary).font(.headline)
                if saveFailed { Label("Could not save this run. Check available storage. Earlier results are unchanged.", systemImage: "exclamationmark.triangle") }
                else if record.failedCheckpoints > 0 && record.outcome != .ended { Text("Results saved. Missed checkpoints · \(record.failedCheckpoints).") }
            }
            LabeledContent("Core ML model", value: Self.kind(record))
            if record.accelerated, !record.encoder.isEmpty {
                LabeledContent("Utterances using Core ML", value: "\(record.encoder.filter { $0.coreMLGroups > 0 }.count) / \(record.encoder.count)")
            }
            if let note = reuseNote { Text(note).font(.subheadline).foregroundStyle(.secondary) }
            if !isRunning, let retention = record.retention, retention.requested {
                Text(retention.kept ? "Model kept for up to 20 seconds." : "Model released (\(Self.why(retention.reason))).").font(.subheadline).foregroundStyle(.secondary)
            }
            LabeledContent("Tap to first text", value: Self.optional(record.timing?.tapToFirstText))
            LabeledContent("Audio to first text", value: firstText)
            LabeledContent("Text updates", value: "\(record.textUpdates)")
            if isRunning {
                LabeledContent("Active engine", value: route)
                LabeledContent("Queued audio", value: seconds(record.waitingSeconds))
            } else {
                LabeledContent("Peak audio backlog", value: seconds(record.longestWaitSeconds))
            }
        }
        if record.timing != nil { measurements }
        if record.accelerated {
            Section("Core ML Setup") {
                Text(preparation)
                if let last = record.preparations.last {
                    ForEach(Array(last.stages.enumerated()), id: \.offset) { _, stage in
                        LabeledContent(Self.title(stage.name), value: seconds(stage.ms / 1000))
                    }
                }
            }
        }
        if !record.encoder.isEmpty {
            Section("Engine by Utterance") {
                ForEach(record.encoder, id: \.id) { segment in
                    VStack(alignment: .leading, spacing: 2) {
                        Text("Utterance \(segment.id) · \(Self.route(segment))")
                        if let reason = Self.reason(segment) { Text(reason).font(.subheadline).foregroundStyle(.secondary) }
                    }
                    .accessibilityElement(children: .combine)
                }
            }
        }
    }

    /// Schema 2 only. A value that was not taken shows as such, never as zero.
    @ViewBuilder private var measurements: some View {
        Section {
            LabeledContent("Audio check", value: Self.optional(record.timing?.audioCheck))
            LabeledContent(record.timing?.engineWasOpen == true ? "Check open engine" : "Open CPU engine", value: Self.optional(record.timing?.open))
            LabeledContent("Tap to audio", value: Self.optional(record.timing?.tapToAudio))
            LabeledContent("CPU before audio", value: Self.optional(record.cpu?.beforeAudio))
            if let ready = record.cpu?.audioUntilReady {
                LabeledContent("CPU until ready", value: Self.optional(ready) + " (overlaps transcription)")
            }
            LabeledContent("CPU during audio", value: Self.optional(record.cpu?.audio) + (record.cpu?.includesPreparation == true ? " (includes setup)" : ""))
        } header: { Text("Timings") } footer: {
            Text("All intervals use the same monotonic clock. Process CPU excludes system services and does not measure energy. A fast load alone cannot confirm a system cache hit.")
        }
        Section {
            LabeledContent("At tap", value: Self.memory(record.memory?.atTap))
            LabeledContent("At audio start", value: Self.memory(record.memory?.atAudio))
            if record.memory?.atReady != nil { LabeledContent("First seen ready", value: Self.memory(record.memory?.atReady)) }
            LabeledContent("Peak (sampled about once a second)", value: Self.memory(record.memory?.highest))
            LabeledContent("At end", value: Self.memory(record.memory?.atEnd))
            if let before = record.releaseBefore {
                Text(Self.release(before)).font(.subheadline).foregroundStyle(.secondary)
            }
        } header: { Text("Memory") } footer: {
            Text("Process memory footprint. The system reports neural memory inside and outside the footprint separately. Keep these figures separate.")
        }
    }

    private var reuseNote: String? {
        guard let reuse = record.reuse, reuse.result != "reused" else { return nil }
        return "Could not reuse the previous model (\(Self.why(reuse.result)))."
    }

    /// What the run really did, from what the library answered. Not a guess.
    static func kind(_ record: Record) -> String {
        // It ended before the first audio, so no engine transcribed anything.
        if record.outcome != nil, record.audioSeconds == 0 { return "Transcription never started" }
        guard record.accelerated else { return "CPU only, acceleration off" }
        if record.reuse?.result == "reused" { return record.preparations.isEmpty ? "Reused previous model" : "Reused, then reloaded" }
        if record.preparations.contains(where: { $0.readyAt != nil }) { return "New load" }
        if record.outcome == nil { return record.preparations.isEmpty ? "CPU first, waiting" : "Loading, CPU first" }
        return record.preparations.isEmpty ? "CPU only, no load" : "CPU only, load incomplete"
    }

    static func outcome(_ record: Record) -> String {
        switch record.outcome {
        case .completed: return "Complete"
        case .stopped: return "Stopped"
        case .background: return "Backgrounded"
        case .failed: return "Failed"
        case .ended, nil: return "Interrupted"
        }
    }

    static func optional(_ value: Double?) -> String {
        guard let value else { return "Unavailable" }
        return String(format: value < 10 ? "%.2f s" : "%.1f s", value)
    }

    static func memory(_ value: Record.Memory?) -> String {
        guard let value else { return "Unavailable" }
        let part = { (title: String, amount: Double?) in amount.map { String(format: ", %@ %.0f", title, $0) } ?? "" }
        return String(format: "%.0f MiB", value.footprintMiB) + part("inside", value.neuralInsideMiB) + part("outside", value.neuralOutsideMiB)
    }

    /// The release before this run, which no record of an earlier run could have.
    static func release(_ before: Record.Release) -> String {
        let request = "Release requested \(optional(before.secondsBeforeTap)) before Start (\(why(before.reason)))."
        guard let seen = before.secondsUntilSeen else { return request + " The model thread had not been seen to finish by then." }
        return request + " The model thread was seen to finish \(optional(seen)) after the request. Footprint changed from \(memory(before.atRequest)) to \(memory(before.whenSeen))."
    }

    static func why(_ reason: String) -> String {
        switch reason {
        case "expired": return "retention expired"
        case "user": return "you tapped Release Now"
        case "choice": return "you turned off retention"
        case "cpuOnly": return "CPU-only run"
        case "background": return "app went into the background"
        case "inactive": return "app interrupted or inactive"
        case "memory", "off-memory": return "memory warning"
        case "off-inactive": return "app interrupted"
        case "notRequested", "end": return "retention off"
        case "notReady": return "model not ready at end"
        case "stopped": return "run stopped"
        case "failed", "ended": return "run ended early"
        case "warnings": return "missed checkpoints"
        case "fallback": return "error during an utterance caused CPU fallback"
        case "storage": return "results not saved"
        case "data": return "data changed, missing, or unreadable"
        case "supplement": return "supplement changed, missing, or invalid"
        case "cache": return "model cache changed or unverified"
        case "gone": return "model gone"
        case "unverified": return "discarded a loaded model that had not been checked for this run"
        case "unused": return "unused in this run"
        case "off-user": return "you switched to CPU"
        case "off-busy", "off-unavailable": return "Core ML unavailable for this run"
        default: return "Unknown cause"
        }
    }

    private var firstText: String {
        guard let at = record.firstTextAt else { return "Pending" }
        let route = record.speech.first { $0.firstTextAt != nil }?.firstTextRoute
        return seconds(at) + (route == "cpu" ? ", CPU" : route == "coreML" ? ", Core ML" : "")
    }

    private func seconds(_ value: Double) -> String { String(format: value < 10 ? "%.2f s" : "%.1f s", value) }

    private var summary: String {
        switch record.outcome {
        case .completed:
            guard record.accelerated else { return "Finished on CPU only." }
            if record.reuse?.result == "reused" {
                return record.preparations.isEmpty ? "Finished. Reused the previous model without reloading it." : "Finished. Reused the previous model at first, then loaded a new one."
            }
            guard let first = record.preparations.first(where: { $0.readyAt != nil }), let updates = first.textUpdatesWhenSeen else {
                return "Finished. The CPU handled all audio. Core ML readiness was never observed."
            }
            return updates > 0 ? "Finished. Text updates before Core ML was seen ready · \(updates)." : "Finished. Core ML was seen ready before the first text."
        case .stopped: return "Stopped before playback finished."
        case .background: return "The run stopped when the app went into the background."
        case .failed: return failure
        case .ended, nil:
            let left = record.controls.contains { $0.action == Record.Outcome.background.rawValue }
            return "Incomplete results. Last record at \(Int(record.elapsed)) s." + (left ? " The app was in the background." : " The cause is unknown.")
        }
    }

    private var failure: String {
        switch record.failure {
        case .recording: return "Invalid recording. Copy input.pcm again."
        case .data: return "Missing or damaged speech data. Copy all eight data files again."
        case .recognition: return "Transcription ended early."
        case .storage: return "Could not start because the record could not be saved."
        case .engine, nil: return "Could not open the recognizer. Try again."
        }
    }

    private var preparation: String {
        switch record.off {
        case .user: return "You switched to CPU."
        case .memory: return "Low memory. The CPU took over from Core ML."
        case .inactive: return "Core ML stopped when the app became inactive. The CPU is still transcribing."
        case .busy: return "The previous model is still loading or closing. Using CPU for now. Try again later."
        case .unavailable:
            return record.controls.contains { $0.result == "unverified" } ? "Discarded an unchecked model. The CPU is still transcribing." : "Setup could not start. Using CPU for now."
        case nil: break
        }
        // A later preparation of this run is described below. A model that was released
        // at a stop or in the background was usable until then. Only a failure is not.
        if record.reuse?.result == "reused", record.preparations.isEmpty {
            return record.modelState == "failed" ? "The previous model failed. The CPU is still transcribing." : "Reused the previous model without setup."
        }
        guard let last = record.preparations.last else { return "Waiting to start." }
        if let ready = last.readyAt {
            return last.state == "failed" ? "First seen ready at \(seconds(ready)). The CPU took over after a later error." : "First seen ready at \(seconds(ready))."
        }
        switch last.state {
        case "failed" where last.stages.last?.name == "check":
            return "The encoder.supplement or model cache check failed. CPU transcription remains available."
        case "failed": return "Setup failed at “\(Self.title(last.stages.last?.name ?? ""))”. The CPU is still transcribing."
        case "preparing":
            guard isRunning else { return "The run ended during “\(Self.title(last.stages.last?.name ?? ""))”." }
            return last.stages.last?.name == "load" ? "Loading. The first load may take a while. The CPU is still transcribing." : "Setting up. The CPU is still transcribing."
        default: return "Setup stopped."
        }
    }

    private var route: String {
        guard let last = record.encoder.last else { return "No speech yet" }
        return last.cpuGroups > 0 ? "CPU" : last.coreMLGroups > 0 ? "Core ML" : "Switching"
    }

    private static func title(_ stage: String) -> String {
        switch stage {
        case "check": return "File check"
        case "restore": return "Model restore"
        case "compile": return "Compilation"
        case "load": return "Model load"
        case "warm-up": return "Warm-up"
        default: return "Setup"
        }
    }

    private static func route(_ segment: Record.Encoder) -> String {
        if segment.coreMLGroups == 0 { return "CPU" }
        if segment.cpuGroups == 0 { return "Core ML" }
        return "Core ML, then CPU"
    }

    private static func reason(_ segment: Record.Encoder) -> String? {
        guard segment.cpuGroups > 0 || segment.cause != "none" else { return nil }
        let reason: String
        switch segment.cause {
        case "not allowed": reason = "Core ML was off at the start"
        case "not ready": reason = "Core ML was still loading"
        case "revoked": reason = "Core ML was disabled mid-utterance"
        case "prediction failed": reason = "Core ML failed"
        case "prediction timed out": reason = "Core ML timed out"
        case "no memory": reason = "Low memory"
        case "history full": reason = "Utterance too long"
        default: reason = "Unknown cause"
        }
        guard segment.replayedGroups > 0 else { return reason }
        return reason + ". Switched to CPU at about \(String(format: "%.1f", Double(segment.coreMLGroups) * 0.16)) s. Handoff took \(Int(segment.replayMs.rounded())) ms."
    }
}
