import SwiftUI
import CoreAudio
import AVFoundation
import ApplicationServices
import AppKit
import Carbon
import Combine

struct GeneralSettingsView: View {
    @EnvironmentObject private var manager: HotkeyManager
    @State private var secureInput = IsSecureEventInputEnabled()
    private let statusRefresh = Timer.publish(every: 2, tolerance: 0.5, on: .main, in: .common).autoconnect()
    @AppStorage(AppPreferenceKey.speechModel) private var speechModel = SpeechModel.selected.rawValue
    @AppStorage(AppPreferenceKey.selectedInputDeviceUID) private var selectedInputDeviceUID = ""
    @AppStorage(AppPreferenceKey.interactionSoundsEnabled) private var interactionSoundsEnabled = false
    @AppStorage(AppPreferenceKey.overlayPosition) private var overlayPositionRaw = OverlayPosition.bottom.rawValue
    @AppStorage(AppPreferenceKey.inlineDictation) private var inlineDictation = true
    @AppStorage(AppPreferenceKey.autoCopyWhenNoFocusedInput) private var autoCopyWhenNoFocusedInput = true
    @AppStorage(AppPreferenceKey.launchAtLogin) private var launchAtLogin = false
    @AppStorage(AppPreferenceKey.showInDock) private var showInDock = false

    @State private var inputDevices: [AudioInputDevice] = []
    @State private var launchAtLoginError: String?

    @State private var mic = AVCaptureDevice.authorizationStatus(for: .audio)
    @State private var accessibility = AXIsProcessTrusted()
    @State private var requestedAccess = false

    private var keyTitle: String { HotkeyPreference.load().solo?.title ?? "Fn" }

    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            GroupBox {
                VStack(alignment: .leading, spacing: 12) {
                    Text("Permissions").font(.headline)
                    HStack {
                        Text("Microphone").foregroundStyle(.secondary)
                        Spacer()
                        if mic == .authorized {
                            Label("Allowed", systemImage: "checkmark.circle")
                        } else {
                            Button(mic == .notDetermined ? "Allow Recording" : "Microphone Settings") {
                                if mic == .notDetermined {
                                    Task {
                                        _ = await AVCaptureDevice.requestAccess(for: .audio)
                                        refreshPermissions()
                                    }
                                } else {
                                    openPrivacy("Microphone")
                                }
                            }
                        }
                    }
                    HStack {
                        Text("Accessibility").foregroundStyle(.secondary)
                        Spacer()
                        if accessibility {
                            Label("Allowed", systemImage: "checkmark.circle")
                        } else {
                            Button(requestedAccess ? "Accessibility Settings" : "Enable \(keyTitle) and Text Insertion") {
                                if requestedAccess {
                                    openPrivacy("Accessibility")
                                } else {
                                    requestedAccess = true
                                    let options = [kAXTrustedCheckOptionPrompt.takeUnretainedValue() as String: true]
                                    _ = AXIsProcessTrustedWithOptions(options as CFDictionary)
                                }
                            }
                        }
                    }
                    if HotkeyPreference.load().solo != nil {
                        HStack {
                            Text("\(keyTitle) Shortcut").foregroundStyle(.secondary)
                            Spacer()
                            if !accessibility {
                                Text("Waiting for access").foregroundStyle(.secondary)
                            } else if !manager.tapConnected {
                                Button("Reconnect \(keyTitle)") { manager.register() }
                            } else if let time = manager.lastSoloTrigger {
                                Text("\(keyTitle) pressed · \(time.formatted(date: .omitted, time: .standard))")
                            } else {
                                Label("Connected", systemImage: "checkmark.circle")
                            }
                        }
                    }
                    if !accessibility {
                        Text("\(keyTitle) and text insertion need Accessibility access. If access is on but Voxt is still waiting, remove the old entry and add Voxt Local from your Applications folder again.")
                            .font(.caption).foregroundStyle(.secondary)
                    } else if secureInput && HotkeyPreference.load().solo != nil {
                        Label("Secure keyboard input may block \(keyTitle). Leave the password field and try a regular text field.", systemImage: "lock")
                            .font(.caption).foregroundStyle(.orange)
                    } else {
                        Text("Start dictation with your shortcut or the menu bar. Voxt records only during dictation.")
                            .font(.caption).foregroundStyle(.secondary)
                    }
                }
                .frame(maxWidth: .infinity, alignment: .leading)
                .padding(8)
            }
            GroupBox {
                VStack(alignment: .leading, spacing: 12) {
                    Text("Speech Model").font(.headline)
                    HStack(alignment: .firstTextBaseline) {
                        Text("Model").foregroundStyle(.secondary)
                        Spacer()
                        Picker("Model", selection: $speechModel) {
                            ForEach(SpeechModel.allCases) { model in
                                Text(model.installed ? model.title : "\(model.title) (not installed)")
                                    .tag(model.rawValue)
                                    .selectionDisabled(!model.installed)
                            }
                        }
                        .labelsHidden()
                        .frame(width: 260)
                        .onChange(of: speechModel) { SpeechModel(rawValue: speechModel)?.choose() }
                    }
                    if !SpeechModel.standard.installed {
                        HStack {
                            Text("The Doubao model is a separate download of about 1.5 GB. Run its install command in Terminal, then reopen Voxt Local.")
                                .font(.caption).foregroundStyle(.secondary)
                            Spacer()
                            Button("Copy Command") {
                                let script = Bundle.main.bundlePath + "/Contents/Resources/SecondPass/install-models.sh"
                                _ = TextDelivery.copy("\"\(script)\"")
                            }
                        }
                    }
                    Text((SpeechModel(rawValue: speechModel) ?? .standard).summary)
                        .font(.caption).foregroundStyle(.secondary)
                    Text("All models run on this Mac. During a dictation, click 中 / EN to change the language.")
                        .font(.caption).foregroundStyle(.secondary)
                }
                .frame(maxWidth: .infinity, alignment: .leading)
                .padding(8)
            }
            GroupBox {
                VStack(alignment: .leading, spacing: 12) {
                    Text("Audio")
                        .font(.headline)

                    HStack(alignment: .firstTextBaseline) {
                        Text("Microphone")
                            .foregroundStyle(.secondary)
                        Spacer()
                        Picker("Microphone", selection: $selectedInputDeviceUID) {
                            Text("System Default").tag("")
                            if !selectedInputDeviceUID.isEmpty && !inputDevices.contains(where: { $0.uid == selectedInputDeviceUID }) {
                                Text("Selected microphone disconnected").tag(selectedInputDeviceUID)
                            }
                            ForEach(inputDevices) { device in
                                Text(device.name).tag(device.uid)
                            }
                        }
                        .labelsHidden()
                        .frame(width: 260)
                    }

                    Toggle("Play Sounds", isOn: $interactionSoundsEnabled)
                    Text("Play a sound when dictation starts and stops.")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
                .frame(maxWidth: .infinity, alignment: .leading)
                .padding(8)
            }

            GroupBox {
                VStack(alignment: .leading, spacing: 12) {
                    Text("Dictation Overlay")
                        .font(.headline)

                    HStack(alignment: .firstTextBaseline) {
                        Text("Position")
                            .foregroundStyle(.secondary)
                        Spacer()
                        Picker("Position", selection: $overlayPositionRaw) {
                            ForEach(OverlayPosition.allCases) { position in
                                Text(position.title).tag(position.rawValue)
                            }
                        }
                        .pickerStyle(.menu)
                        .labelsHidden()
                        .frame(width: 180, alignment: .trailing)
                    }

                    Text("Show the elapsed time and live transcript.")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
                .frame(maxWidth: .infinity, alignment: .leading)
                .padding(8)
            }

            GroupBox {
                VStack(alignment: .leading, spacing: 12) {
                    Text("Output")
                        .font(.headline)

                    Toggle("Insert Text as I Speak", isOn: $inlineDictation)
                    Text("Voxt types as you speak in supported fields. In other fields, it shows a preview and inserts the text when you finish.")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                    Toggle("Copy locally if text insertion fails", isOn: $autoCopyWhenNoFocusedInput)
                    Text("Switching apps or interrupting a recording stops insertion. The full transcript stays in History.")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
                .frame(maxWidth: .infinity, alignment: .leading)
                .padding(8)
            }

            GroupBox {
                VStack(alignment: .leading, spacing: 12) {
                    Text("App Behavior")
                        .font(.headline)

                    Toggle("Open at Login", isOn: Binding(get: { launchAtLogin }, set: { enabled in
                        do {
                            try AppBehaviorController.setLaunchAtLogin(enabled)
                            launchAtLogin = AppBehaviorController.launchAtLoginIsEnabled()
                            launchAtLoginError = nil
                        } catch {
                            launchAtLoginError = "Could not change this setting. Check Login Items in System Settings."
                        }
                    }))
                    Text("Start Voxt Local when you log in to this Mac.")
                        .font(.caption)
                        .foregroundStyle(.secondary)

                    Toggle("Show in Dock", isOn: $showInDock)
                    Text("You can always open Settings from the menu bar.")
                        .font(.caption)
                        .foregroundStyle(.secondary)

                    if let launchAtLoginError {
                        Text(launchAtLoginError)
                            .font(.caption)
                            .foregroundStyle(.red)
                    }
                }
                .frame(maxWidth: .infinity, alignment: .leading)
                .padding(8)
            }
        }
        .onAppear {
            refreshInputDevices()
            refreshPermissions()
            launchAtLogin = AppBehaviorController.launchAtLoginIsEnabled()
        }
        .onReceive(NotificationCenter.default.publisher(for: NSApplication.didBecomeActiveNotification)) { _ in
            refreshPermissions()
            refreshInputDevices()
        }
        .onReceive(statusRefresh) { _ in
            if NSApp.windows.contains(where: { $0.isVisible && $0.canBecomeKey }) { refreshPermissions() }
        }
        .onChange(of: manager.registered) { refreshPermissions() }
        .onChange(of: showInDock) { _, newValue in
            AppBehaviorController.applyDockVisibility(showInDock: newValue)
        }
    }

    private func refreshInputDevices() {
        inputDevices = AudioInputDeviceManager.availableInputDevices()
    }

    private func refreshPermissions() {
        mic = AVCaptureDevice.authorizationStatus(for: .audio)
        accessibility = AXIsProcessTrusted()
        secureInput = IsSecureEventInputEnabled()
    }

    private func openPrivacy(_ pane: String) {
        if let url = URL(string: "x-apple.systempreferences:com.apple.preference.security?Privacy_\(pane)") {
            NSWorkspace.shared.open(url)
        }
    }
}
