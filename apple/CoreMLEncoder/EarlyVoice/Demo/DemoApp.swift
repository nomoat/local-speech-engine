// A manual test, not a product. It plays one fixed recording through the CPU
// engine at its real speed, while Core ML is prepared, and shows what happens. No
// microphone, sound, network or background use.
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

    let identity: [String: String]
    let configured: Bool
    private let input: Input
    private let store: Store
    private var run: DemoRun?
    private var voice: EarlyVoice?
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
        refresh()
    }

    func refresh() {
        guard !isRunning else { return }
        missing = input.missing
        hasSupplement = input.hasSupplement
    }

    func start(accelerated: Bool) {
        refresh()
        guard !isRunning, configured, missing.isEmpty, UIApplication.shared.applicationState == .active else { return }
        let first = Record(identity: identity, accelerated: accelerated)
        // Reads the state when it is drawn, so an old one never replaces a stop.
        let run = DemoRun(input: input, store: store, voice: voice, record: first) { [weak self] in
            DispatchQueue.main.async { MainActor.assumeIsolated { self?.show() } }
        }
        self.run = run
        record = first
        isRunning = true
        isStopping = false
        saveFailed = false
        isEarlier = false
        leftUnreadable = false
        idleTimerWasDisabled = UIApplication.shared.isIdleTimerDisabled
        UIApplication.shared.isIdleTimerDisabled = true
        Task {
            let result = await Task.detached(priority: .userInitiated) { await run.perform() }.value
            voice = result.voice
            record = result.record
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
    func memoryWarning() { change { $0.turnOff(.memory) } }
    func stop() {
        change { $0.stop(.stopped) }
        isStopping = isRunning
    }

    /// Waits for one small file, because the system can suspend the app right after this.
    func enteredBackground() {
        change { $0.stop(.background) }
        isStopping = isRunning
        run?.save()
    }
}

struct DemoView: View {
    @StateObject private var demo = Demo()

    var body: some View {
        NavigationStack {
            List {
                if demo.isRunning { controls } else { introduction }
                if demo.leftUnreadable {
                    Section { Text("The last interrupted record was unreadable and was saved separately. Any results below are from an earlier run.") }
                }
                if let record = demo.record {
                    RecordView(record: record, isRunning: demo.isRunning, saveFailed: demo.saveFailed, isEarlier: demo.isEarlier,
                               isOtherBuild: record.identity != demo.identity)
                }
                Section {} footer: { Text(limits) }
            }
            .navigationTitle("Local ASR Lab")
            .navigationBarTitleDisplayMode(.inline)
        }
        .onReceive(NotificationCenter.default.publisher(for: UIApplication.didEnterBackgroundNotification)) { _ in demo.enteredBackground() }
        .onReceive(NotificationCenter.default.publisher(for: UIApplication.didReceiveMemoryWarningNotification)) { _ in demo.memoryWarning() }
        .onReceive(NotificationCenter.default.publisher(for: UIApplication.didBecomeActiveNotification)) { _ in demo.refresh() }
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
                Text("Playback is silent. Keep the app in the foreground or the run will stop.")
            }
        }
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
            LabeledContent("First text", value: firstText)
            LabeledContent("Text updates", value: "\(record.textUpdates)")
            if isRunning {
                LabeledContent("Active engine", value: route)
                LabeledContent("Queued audio", value: seconds(record.waitingSeconds))
            } else {
                LabeledContent("Peak audio backlog", value: seconds(record.longestWaitSeconds))
            }
        }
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
        case .busy: return "The previous model is still loading or closing. Using CPU for now. Try again later."
        case .unavailable: return "Setup could not start. Using CPU for now."
        case nil: break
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
