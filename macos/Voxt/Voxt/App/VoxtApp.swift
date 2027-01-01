import SwiftUI
import AppKit
import ApplicationServices
import CoreAudio
import AVFoundation
import Darwin
import OSLog

enum OverlayPosition: String, CaseIterable, Identifiable {
    case bottom
    case top

    var id: String { rawValue }

    var title: String {
        switch self {
        case .bottom: return String(localized: "Bottom")
        case .top: return String(localized: "Top")
        }
    }
}

enum AppPreferenceKey {
    static let hotkeyKeyCode = "hotkeyKeyCode"
    static let hotkeyModifiers = "hotkeyModifiers"
    static let hotkeyTriggerMode = "hotkeyTriggerMode"
    static let selectedInputDeviceUID = "selectedInputDeviceUID"
    static let interactionSoundsEnabled = "interactionSoundsEnabled"
    static let overlayPosition = "overlayPosition"
    static let inlineDictation = "inlineDictation"
    static let autoCopyWhenNoFocusedInput = "autoCopyWhenNoFocusedInput"
    static let secondPass = "secondPass"
    static let hotwords = "hotwords"
    static let speechModel = "speechModel"
    static let chineseModel = "chineseModel"
    static let launchAtLogin = "launchAtLogin"
    static let showInDock = "showInDock"
}

#if !VOXT_UI_TESTS
@main
struct VoxtApp: App {
    @NSApplicationDelegateAdaptor(AppDelegate.self) var appDelegate
    var body: some Scene {
        Settings {
            SettingsView(historyStore: appDelegate.historyStore, navigation: appDelegate.navigation)
                .environmentObject(appDelegate.hotkeyManager)
                .frame(width: 760, height: 560)
        }
        .commands {
            CommandGroup(replacing: .appSettings) {
                Button("Settings…") { appDelegate.openSettings() }
                    .keyboardShortcut(",", modifiers: .command)
            }
        }
    }
}
#endif

@MainActor
class AppDelegate: NSObject, NSApplicationDelegate, NSMenuDelegate {
    private enum Phase { case idle, authorizing, recording, finishing }
    private var phase = Phase.idle {
        didSet { hotkeyManager.watchSessionKeys(phase == .recording) }
    }
    private let timing = Logger(subsystem: "com.nomoat.VoxtLocal", category: "latency")
    private var beganAt: TimeInterval = 0
    private func milliseconds(since time: TimeInterval) -> Int {
        Int((ProcessInfo.processInfo.systemUptime - time) * 1000)
    }
    private var transcriber: LocalTranscriber?
    private var destination: TextDelivery?
    private var requestID: UUID?
    private var hideTask: DispatchWorkItem?
    private var settingsWindowController: NSWindowController?
    private var recovering = false
    private var storeLock: Int32 = -1
    let navigation = SettingsNavigation()
    let historyStore = TranscriptionHistoryStore()
    private let interactionSoundPlayer = InteractionSoundPlayer()

    let hotkeyManager = HotkeyManager()
    private let overlayWindow = RecordingOverlayWindow()
    private let languagePanel = LanguagePanel()
    private let overlayState = OverlayState()
    private var statusItem: NSStatusItem?

    func applicationDidFinishLaunching(_ notification: Notification) {
        HotkeyPreference.registerDefaults()
        let defaults = UserDefaults.standard
        if defaults.string(forKey: AppPreferenceKey.selectedInputDeviceUID) == nil {
            let oldID = defaults.integer(forKey: "selectedInputDeviceID")
            let previous = oldID > 0 ? AudioInputDeviceManager.availableInputDevices()
                .first(where: { $0.id == AudioDeviceID(clamping: oldID) })?.uid : nil
            defaults.set(previous ?? "", forKey: AppPreferenceKey.selectedInputDeviceUID)
        }
        UserDefaults.standard.register(defaults: [AppPreferenceKey.autoCopyWhenNoFocusedInput: true,
                                                 AppPreferenceKey.inlineDictation: true,
                                                 AppPreferenceKey.secondPass: true])
        AppBehaviorController.applyDockVisibility(showInDock: UserDefaults.standard.bool(forKey: AppPreferenceKey.showInDock))
        do {
            try LocalStorage.prepare(LocalStorage.home)
            let file = LocalStorage.home.appendingPathComponent(".lock")
            storeLock = Darwin.open(file.path, O_RDWR | O_CREAT | O_NOFOLLOW | O_CLOEXEC, 0o600)
            guard storeLock >= 0, flock(storeLock, LOCK_EX | LOCK_NB) == 0 else {
                NSApp.terminate(nil)
                return
            }
        } catch {
            let alert = NSAlert()
            alert.messageText = "Could not create the dictation folder"
            alert.informativeText = "Check available disk space and the permissions on your Application Support folder, then reopen Voxt Local."
            alert.runModal()
            NSApp.terminate(nil)
            return
        }

        statusItem = NSStatusBar.system.statusItem(withLength: NSStatusItem.squareLength)
        if let button = statusItem?.button {
            if let icon = NSImage(named: "voxt") {
                icon.size = NSSize(width: 18, height: 18)
                icon.isTemplate = true
                button.image = icon
            } else {
                button.image = NSImage(systemSymbolName: "waveform.circle", accessibilityDescription: "Voxt Local")
            }
            button.image?.accessibilityDescription = "Voxt Local"
            button.toolTip = "Voxt Local"
            button.setAccessibilityLabel("Voxt Local")
        }
        let menu = NSMenu()
        menu.delegate = self
        menu.autoenablesItems = false
        statusItem?.menu = menu
        setupHotkey()
        let workspace = NSWorkspace.shared.notificationCenter
        for name in [NSWorkspace.willSleepNotification, NSWorkspace.sessionDidResignActiveNotification] {
            workspace.addObserver(self, selector: #selector(interrupt), name: name, object: nil)
        }
        workspace.addObserver(self, selector: #selector(refreshFn),
                              name: NSWorkspace.didWakeNotification, object: nil)
        workspace.addObserver(self, selector: #selector(frontmostChanged(_:)),
                              name: NSWorkspace.didActivateApplicationNotification, object: nil)
        DistributedNotificationCenter.default().addObserver(
            self, selector: #selector(interrupt), name: Notification.Name("com.apple.screenIsLocked"), object: nil
        )
        recoverDrafts()
        let firstLaunch = !UserDefaults.standard.bool(forKey: "shownFirstSetup")
        let setup = firstLaunch || CommandLine.arguments.contains("--setup")
        if setup { UserDefaults.standard.set(true, forKey: "shownFirstSetup") }
        DispatchQueue.main.async { [weak self] in
            guard let self else { return }
            if SpeechModel.needsChoice { self.askLanguage() }
            if setup, !self.hotkeyManager.registered || AVCaptureDevice.authorizationStatus(for: .audio) != .authorized {
                self.presentSettings(activate: false)
            }
        }
    }

    private func askLanguage() {
        let alert = NSAlert()
        alert.messageText = "你说哪种语言？ / Which language do you speak?"
        alert.informativeText = "录音时可以随时点 中 / EN 切换。\nClick 中 / EN during a dictation to change it."
        alert.addButton(withTitle: "中文")
        alert.addButton(withTitle: "English")
        NSApp.activate(ignoringOtherApps: true)
        SpeechModel.model(english: alert.runModal() == .alertSecondButtonReturn).choose()
    }

    func applicationShouldHandleReopen(_ sender: NSApplication, hasVisibleWindows flag: Bool) -> Bool {
        openSettings()
        return false
    }

    @objc private func refreshFn() { hotkeyManager.refreshTap() }

    func applicationDidBecomeActive(_ notification: Notification) { refreshFn() }

    private func setupHotkey() {
        hotkeyManager.onKeyDown = { [weak self] in
            guard let self else { return }
            if HotkeyPreference.loadTriggerMode() == .tap || self.phase == .idle {
                self.toggle()
            }
        }
        hotkeyManager.onKeyUp = { [weak self] in
            guard let self, HotkeyPreference.loadTriggerMode() == .longPress else { return }
            self.stop(interrupted: false)
        }
        hotkeyManager.onConfirm = { [weak self] in self?.stop(interrupted: false) }
        hotkeyManager.onCancel = { [weak self] in self?.cancel() }
        hotkeyManager.register()
        if !hotkeyManager.registered {
            notice(HotkeyPreference.load().solo.map { "Enable \($0.title) and text insertion in Settings" }
                   ?? "Choose another shortcut in Settings")
        }
    }

    func menuNeedsUpdate(_ menu: NSMenu) {
        menu.removeAllItems()
        func add(_ title: String, _ action: Selector?, _ key: String = "", enabled: Bool = true) {
            let item = NSMenuItem(title: title, action: action, keyEquivalent: key)
            item.target = self
            item.isEnabled = enabled
            menu.addItem(item)
        }
        let shortcut = HotkeyPreference.displayString(for: HotkeyPreference.load())
        let title: String
        switch phase {
        case .recording: title = "Stop Dictation"
        case .idle: title = "Start Dictation"
        case .authorizing: title = "Waiting for Microphone Access"
        case .finishing: title = "Saving Dictation…"
        }
        hotkeyManager.refreshTap()
        let solo = HotkeyPreference.load().solo
        let keyTitle = hotkeyManager.registered ? shortcut : (solo.map { "\($0.title) disconnected" } ?? "Shortcut unavailable")
        add("\(title)    \(keyTitle)",
            #selector(toggle), enabled: phase == .idle || phase == .recording)
        if AVCaptureDevice.authorizationStatus(for: .audio) != .authorized || !AXIsProcessTrusted() {
            add("Set Up \(solo?.title ?? "Fn"), Microphone, and Text Insertion…", #selector(openPermissions))
        }
        menu.addItem(.separator())
        add("Copy Last Transcript", #selector(copyLatest), enabled: !historyStore.entries.isEmpty)
        add("History…", #selector(openHistory))
        if recovering {
            add("Recovering Dictation…", nil, enabled: false)
        } else if phase == .idle, (try? DictationDraft.pending().isEmpty) != true {
            add("Retry Recording Recovery", #selector(recoverDrafts))
        }
        menu.addItem(.separator())
        let models = NSMenu()
        models.autoenablesItems = false
        let selected = SpeechModel.selected
        for model in SpeechModel.allCases {
            let item = NSMenuItem(title: model.title, action: #selector(chooseModel), keyEquivalent: "")
            item.target = self
            item.representedObject = model.rawValue
            item.state = model == selected ? .on : .off
            item.isEnabled = model.installed
            models.addItem(item)
        }
        let choice = NSMenuItem(title: "Speech Model", action: nil, keyEquivalent: "")
        choice.submenu = models
        menu.addItem(choice)
        if !hotkeyManager.registered { add("Change Shortcut…", #selector(openHotkey)) }
        add("Settings…", #selector(openSettings), ",")
        add("Quit Voxt Local", #selector(quit), "q")
    }

    @objc private func toggle() {
        switch phase {
        case .recording, .authorizing: stop(interrupted: false)
        case .idle: requestRecording()
        case .finishing: break
        }
    }

    private func requestRecording() {
        beganAt = ProcessInfo.processInfo.systemUptime
        destination = TextDelivery()
        switch AVCaptureDevice.authorizationStatus(for: .audio) {
        case .authorized:
            begin()
        case .notDetermined:
            let token = UUID()
            phase = .authorizing
            requestID = token
            Task { @MainActor in
                let granted = await AVCaptureDevice.requestAccess(for: .audio)
                guard token == requestID, phase == .authorizing else { return }
                requestID = nil
                if granted {
                    begin()
                } else {
                    denyRecording()
                }
            }
        default:
            denyRecording()
        }
    }

    private func denyRecording() {
        phase = .idle
        destination = nil
        notice("Allow microphone access in System Settings")
    }

    private var sounds: Bool { UserDefaults.standard.bool(forKey: AppPreferenceKey.interactionSoundsEnabled) }

    private func begin() {
        do {
            let draft = try DictationDraft.start()
            let model = SpeechModel.selected
            timing.notice("model=\(model.rawValue, privacy: .public)")
            let recorder = LocalTranscriber(draft: draft, recognizer: model.recognizer())
            transcriber = recorder
            phase = .recording
            let preferred = UserDefaults.standard.string(forKey: AppPreferenceKey.selectedInputDeviceUID) ?? ""
            hideTask?.cancel()
            overlayState.reset()
            var receivedFrame = false
            var showedText = false
            recorder.startRecording(device: preferred, level: { [weak self] level, seconds in
                guard let self, self.phase == .recording, self.transcriber?.draft.id == draft.id else { return }
                if !self.overlayState.isRecording {
                    self.overlayState.isRecording = true
                    self.overlayState.message = ""
                    self.statusItem?.button?.toolTip = "Dictating"
                    if !receivedFrame {
                        let ms = self.milliseconds(since: self.beganAt)
                        self.timing.notice("first_pcm_ms=\(ms, privacy: .public)")
                        if self.sounds { self.interactionSoundPlayer.playStart() }
                    }
                    receivedFrame = true
                }
                self.overlayState.audioLevel = level
                self.overlayState.seconds = seconds
            }, preview: { [weak self] text in
                guard let self, self.transcriber?.draft.id == draft.id else { return }
                self.overlayState.transcribedText = OverlayState.tail(text)
                if self.phase == .recording {
                    if !showedText {
                        let ms = self.milliseconds(since: self.beganAt)
                        self.timing.notice("first_text_ms=\(ms, privacy: .public)")
                        showedText = true
                    }
                    self.destination?.update(text)
                }
            }, connecting: { [weak self] in
                guard let self, self.phase == .recording, self.transcriber?.draft.id == draft.id else { return }
                self.overlayState.isRecording = false
                self.overlayState.message = receivedFrame ? "Reconnecting microphone…" : "Connecting microphone…"
                self.statusItem?.button?.toolTip = self.overlayState.message
            }, interrupted: { [weak self] startFailed in
                guard let self, self.transcriber?.draft.id == draft.id else { return }
                self.stop(interrupted: true, startFailed: startFailed)
            })
            // Audio capture and model loading are already in flight before
            // drawing the panel or messaging a potentially slow editor.
            showOverlay()
            showLanguage()
            statusItem?.button?.contentTintColor = .systemRed
            destination?.prepare(inline: UserDefaults.standard.bool(forKey: AppPreferenceKey.inlineDictation))
        } catch {
            phase = .idle
            destination = nil
            notice("Could not save audio. Check disk space.")
        }
    }

    /// Esc: type nothing more, take back what this dictation typed, and keep
    /// the text in the history only.
    private func cancel() {
        guard phase == .recording else { return }
        destination?.retract()
        destination = nil
        stop(interrupted: true, canceled: true)
    }

    private func stop(interrupted: Bool, startFailed: Bool = false, canceled: Bool = false) {
        if phase == .authorizing {
            requestID = nil
            destination = nil
            phase = .idle
            return
        }
        guard phase == .recording, let recorder = transcriber else { return }
        let stoppedAt = ProcessInfo.processInfo.systemUptime
        phase = .finishing
        languagePanel.hide()
        overlayState.isRecording = false
        overlayState.message = ""
        overlayState.isProcessing = true
        statusItem?.button?.contentTintColor = nil
        statusItem?.button?.toolTip = "Voxt Local"
        if sounds && !startFailed { interactionSoundPlayer.playEnd() }

        let draft = recorder.draft
        recorder.stopRecording(polish: !interrupted) { [weak self] result, failed in
            guard let self else { return }
            self.transcriber = nil
            self.phase = .idle
            defer { self.destination = nil }
            let stopped = interrupted || failed
            guard let result else {
                self.notice("Draft pending. Retry from the menu bar.")
                return
            }
            do {
                try self.historyStore.commit(result, draft: draft, interrupted: stopped)
            } catch {
                self.notice("Could not save history. Audio kept.")
                return
            }
            let copy = UserDefaults.standard.bool(forKey: AppPreferenceKey.autoCopyWhenNoFocusedInput)
            if result.missing > 0 {
                self.notice("Recovery pending. Retry from the menu bar.")
            } else if startFailed {
                self.notice("Check the selected microphone")
            } else if !stopped && result.duration == 0 {
                self.notice("Microphone connection canceled")
            } else if result.text.isEmpty {
                self.notice(canceled ? "Canceled" : stopped ? "Recording stopped. No speech detected." : "No speech detected")
            } else if canceled {
                self.notice("Canceled. Transcript saved in History.", success: true)
            } else if stopped {
                self.notice(copy && TextDelivery.copy(result.text) ? "Interrupted. Copied. Press ⌘V to paste."
                            : "Interrupted. Transcript saved in History.", success: true)
            } else {
                let message = self.destination?.deliver(result.text, copyIfNeeded: copy) ?? "Saved in History"
                let ms = self.milliseconds(since: stoppedAt)
                self.timing.notice("finish_ms=\(ms, privacy: .public)")
                self.notice(message, success: true)
            }
        }
    }

    @objc private func frontmostChanged(_ note: Notification) {
        guard phase == .recording || phase == .finishing, let target = destination?.pid,
              let active = note.userInfo?[NSWorkspace.applicationUserInfoKey] as? NSRunningApplication else { return }
        if active.processIdentifier != target { destination?.leave() }
    }

    @objc private func interrupt() {
        destination?.leave()
        stop(interrupted: true)
    }

    func applicationWillTerminate(_ notification: Notification) {
        hotkeyManager.stop()
        NSWorkspace.shared.notificationCenter.removeObserver(self)
        DistributedNotificationCenter.default().removeObserver(self)
        // stopRecording synchronously drains PCM writes. Any inference still
        // pending at process exit is retried from those files at next launch.
        interrupt()
    }

    @objc private func recoverDrafts() {
        guard !recovering, phase == .idle else { return }
        guard let drafts = try? DictationDraft.pending() else {
            notice("Could not read the draft")
            return
        }
        guard !drafts.isEmpty else { return }
        recovering = true
        Task { @MainActor in
            var restored = 0
            var pending = 0
            for draft in drafts {
                do {
                    let result = try await Task.detached(priority: .utility) {
                        try draft.collect(retrying: SpeechModel.selected.recognizer())
                    }.value
                    try historyStore.commit(result, draft: draft, interrupted: true)
                    if result.missing > 0 { pending += 1 }
                    else if !result.text.isEmpty { restored += 1 }
                } catch {
                    pending += 1
                }
            }
            recovering = false
            if phase == .idle {
                if pending > 0 { notice("\(pending) pending. Retry from the menu bar.") }
                else if restored > 0 { notice("Recovered \(restored). See History.", success: true) }
            }
        }
    }

    private var overlayPosition: OverlayPosition {
        OverlayPosition(rawValue: UserDefaults.standard.string(forKey: AppPreferenceKey.overlayPosition) ?? "") ?? .bottom
    }

    private func showOverlay() {
        overlayWindow.show(state: overlayState, position: overlayPosition)
    }

    private func showLanguage() {
        languagePanel.show(english: SpeechModel.selected.english, position: overlayPosition) { [weak self] english in
            self?.use(SpeechModel.model(english: english))
        }
    }

    /// Keep the choice. A running dictation keeps its text and continues with the new model.
    private func use(_ model: SpeechModel) {
        let previous = SpeechModel.selected
        model.choose()
        guard phase == .recording, model != previous else { return }
        transcriber?.change(to: model.recognizer())
        showLanguage()
    }

    private func notice(_ message: String, success: Bool = false) {
        hideTask?.cancel()
        overlayState.reset()
        overlayState.isCompleting = success
        overlayState.message = message
        showOverlay()
        let task = DispatchWorkItem { [weak self] in self?.overlayWindow.hide() }
        hideTask = task
        let brief = message == "Inserted" || message == "Pasted"
        DispatchQueue.main.asyncAfter(deadline: .now() + (brief ? 0.9 : 3.0), execute: task)
    }

    @objc private func copyLatest() {
        if let text = historyStore.entries.first?.text, TextDelivery.copy(text), phase == .idle {
            notice("Last transcript copied", success: true)
        }
    }

    @objc private func chooseModel(_ item: NSMenuItem) {
        if let model = (item.representedObject as? String).flatMap(SpeechModel.init) { use(model) }
    }

    @objc private func quit() { NSApp.terminate(nil) }
    @objc private func openPermissions() { navigation.tab = .general; openSettings() }
    @objc private func openHistory() { navigation.tab = .history; openSettings() }
    @objc private func openHotkey() { navigation.tab = .hotkey; openSettings() }

    @objc func openSettings() { presentSettings(activate: true) }

    private func presentSettings(activate: Bool) {
        if let window = settingsWindowController?.window {
            centerAndBringWindowToFront(window)
            return
        }

        let contentView = SettingsView(historyStore: historyStore, navigation: navigation)
            .environmentObject(hotkeyManager)
            .frame(width: 760, height: 560)
        let hostingController = NSHostingController(rootView: contentView)

        let window = NSWindow(
            contentRect: NSRect(x: 0, y: 0, width: 760, height: 560),
            styleMask: [.titled, .closable, .miniaturizable, .fullSizeContentView],
            backing: .buffered,
            defer: false
        )
        window.title = ""
        window.titleVisibility = .hidden
        window.titlebarAppearsTransparent = true
        window.toolbar = nil
        window.isOpaque = false
        window.backgroundColor = .clear
        window.isMovableByWindowBackground = true
        window.contentViewController = hostingController
        window.isReleasedWhenClosed = false
        window.level = .normal
        positionWindowTrafficLightButtons(window)

        let controller = NSWindowController(window: window)
        controller.shouldCascadeWindows = false
        settingsWindowController = controller
        window.center()
        if activate { controller.showWindow(nil) }
        positionWindowTrafficLightButtons(window)
        DispatchQueue.main.async { [weak self, weak window] in
            guard let self, let window else { return }
            self.positionWindowTrafficLightButtons(window)
        }
        if activate {
            bringWindowToFront(window)
        } else {
            // First launch presents only our own controls. Do not steal keyboard
            // focus or ask the OS for microphone or Accessibility permission.
            window.orderFrontRegardless()
        }
    }

    private func bringWindowToFront(_ window: NSWindow) {
        NSApp.activate()
        window.makeKeyAndOrderFront(nil)
        window.orderFrontRegardless()
    }

    private func centerAndBringWindowToFront(_ window: NSWindow) {
        window.center()
        bringWindowToFront(window)
        positionWindowTrafficLightButtons(window)
    }

    private func positionWindowTrafficLightButtons(_ window: NSWindow) {
        guard let closeButton = window.standardWindowButton(.closeButton),
              let miniaturizeButton = window.standardWindowButton(.miniaturizeButton),
              let zoomButton = window.standardWindowButton(.zoomButton),
              let container = closeButton.superview
        else {
            return
        }

        let leftInset: CGFloat = 22
        let topInset: CGFloat = 19
        let spacing: CGFloat = 6

        let buttonSize = closeButton.frame.size
        let y = container.bounds.height - topInset - buttonSize.height
        let closeX = leftInset
        let miniaturizeX = closeX + buttonSize.width + spacing
        let zoomX = miniaturizeX + buttonSize.width + spacing

        closeButton.translatesAutoresizingMaskIntoConstraints = true
        miniaturizeButton.translatesAutoresizingMaskIntoConstraints = true
        zoomButton.translatesAutoresizingMaskIntoConstraints = true

        closeButton.setFrameOrigin(CGPoint(x: closeX, y: y))
        miniaturizeButton.setFrameOrigin(CGPoint(x: miniaturizeX, y: y))
        zoomButton.setFrameOrigin(CGPoint(x: zoomX, y: y))
    }

}
