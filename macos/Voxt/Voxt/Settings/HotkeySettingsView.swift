import SwiftUI
import AppKit
import Carbon

private struct HotkeyConflictRule {
    let keyCode: UInt16
    let modifiers: NSEvent.ModifierFlags
    let messageKey: String
}

private let hotkeyConflictRules: [HotkeyConflictRule] = [
    HotkeyConflictRule(keyCode: UInt16(kVK_Space), modifiers: [.command], messageKey: "Conflicts with Spotlight (⌘Space)."),
    HotkeyConflictRule(keyCode: UInt16(kVK_Space), modifiers: [.command, .option], messageKey: "Conflicts with Finder Search (⌥⌘Space)."),
    HotkeyConflictRule(keyCode: UInt16(kVK_Tab), modifiers: [.command], messageKey: "Conflicts with the app switcher (⌘Tab)."),
    HotkeyConflictRule(keyCode: UInt16(kVK_ANSI_Grave), modifiers: [.command], messageKey: "Conflicts with window switching (⌘`)."),
    HotkeyConflictRule(keyCode: UInt16(kVK_ANSI_Q), modifiers: [.command], messageKey: "Conflicts with Quit (⌘Q)."),
    HotkeyConflictRule(keyCode: UInt16(kVK_ANSI_H), modifiers: [.command], messageKey: "Conflicts with Hide (⌘H)."),
    HotkeyConflictRule(keyCode: UInt16(kVK_ANSI_M), modifiers: [.command], messageKey: "Conflicts with Minimize (⌘M)."),
    HotkeyConflictRule(keyCode: UInt16(kVK_ANSI_W), modifiers: [.command], messageKey: "Conflicts with Close (⌘W).")
]

struct HotkeySettingsView: View {
    @EnvironmentObject var manager: HotkeyManager
    @State private var listening = false
    @Environment(\.controlActiveState) private var activeState
    @AppStorage(AppPreferenceKey.hotkeyKeyCode) private var hotkeyKeyCode = Int(HotkeyPreference.defaultKeyCode)
    @AppStorage(AppPreferenceKey.hotkeyModifiers) private var hotkeyModifiers = Int(HotkeyPreference.defaultModifiers.rawValue)
    @AppStorage(AppPreferenceKey.hotkeyTriggerMode) private var hotkeyTriggerMode = HotkeyPreference.defaultTriggerMode.rawValue

    private var hotkeyBinding: Binding<UInt16> {
        Binding(
            get: { UInt16(clamping: hotkeyKeyCode) },
            set: { hotkeyKeyCode = Int($0) }
        )
    }

    private var modifierBinding: Binding<NSEvent.ModifierFlags> {
        Binding(
            get: { NSEvent.ModifierFlags(rawValue: UInt(clamping: hotkeyModifiers)).intersection(.hotkeyRelevant) },
            set: { hotkeyModifiers = Int($0.rawValue) }
        )
    }

    private var currentHotkey: HotkeyPreference.Hotkey {
        HotkeyPreference.Hotkey(
            keyCode: hotkeyBinding.wrappedValue,
            modifiers: modifierBinding.wrappedValue
        )
    }

    private var triggerModeBinding: Binding<HotkeyPreference.TriggerMode> {
        Binding(
            get: { HotkeyPreference.TriggerMode(rawValue: hotkeyTriggerMode) ?? .tap },
            set: { hotkeyTriggerMode = $0.rawValue }
        )
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            GroupBox {
                VStack(alignment: .leading, spacing: 12) {
                    Text("Shortcut")
                        .font(.headline)

                    shortcutInput(
                        titleKey: "Dictation",
                        hotkey: currentHotkey,
                        isRecording: listening,
                        onFocus: { listening = true },
                        onReset: {
                            listening = false
                            hotkeyBinding.wrappedValue = HotkeyPreference.defaultKeyCode
                            modifierBinding.wrappedValue = HotkeyPreference.defaultModifiers
                        }
                    )

                    if listening {
                        Text("Press a key combination, Fn, or Right ⌘. Press Esc to cancel.")
                            .font(.caption).foregroundStyle(.secondary)
                    } else if !manager.registered, let solo = currentHotkey.solo {
                        Text("\(solo.title) is disconnected. Check permissions in General.")
                            .font(.callout).foregroundStyle(.orange)
                    } else if !manager.registered {
                        Text("That shortcut is taken. Choose another or start dictation from the menu bar.")
                            .font(.callout).foregroundStyle(.red)
                    } else if let conflict = hotkeyConflictMessage(for: currentHotkey) {
                        Text(conflict).font(.caption).foregroundStyle(.orange)
                    }
                    HotkeyRecorderView(keyCode: hotkeyBinding, modifiers: modifierBinding, isRecording: $listening)
                    .frame(width: 0, height: 0)

                    HStack(alignment: .center, spacing: 12) {
                        Text("Activation")
                            .foregroundStyle(.secondary)
                        Spacer()
                        Picker("Activation", selection: triggerModeBinding) {
                            ForEach(HotkeyPreference.TriggerMode.allCases) { mode in
                                Text(mode.title).tag(mode)
                            }
                        }
                        .labelsHidden()
                        .pickerStyle(.menu)
                        .frame(width: 220, alignment: .trailing)
                    }
                }
                .frame(maxWidth: .infinity, alignment: .leading)
                .padding(8)
            }

            GroupBox {
                VStack(alignment: .leading, spacing: 8) {
                    Text("Tips")
                        .font(.headline)
                    Text("Tap Fn (Globe) to start. Tap it again or press Return to insert the text. Esc cancels and keeps the transcript in History. Fn combinations still work normally. You can also use Right ⌘ or a shortcut with Control, Option, or Command.")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
                .frame(maxWidth: .infinity, alignment: .leading)
                .padding(8)
            }
        }
        .onChange(of: listening) {
            if listening { manager.unregister() } else { manager.register() }
        }
        .onChange(of: hotkeyTriggerMode) { manager.register() }
        .onChange(of: currentHotkey) {
            if !listening { manager.register() }
        }
        .onChange(of: activeState) {
            if activeState == .inactive { listening = false }
        }
        .onDisappear {
            if listening { listening = false; manager.register() }
        }
    }

    private func hotkeyConflictMessage(for hotkey: HotkeyPreference.Hotkey) -> String? {
        return hotkeyConflictRules.first {
            hotkey.keyCode == $0.keyCode && hotkey.modifiers == $0.modifiers
        }.map { NSLocalizedString($0.messageKey, comment: "") }
    }

    @ViewBuilder
    private func shortcutInput(
        titleKey: LocalizedStringKey,
        hotkey: HotkeyPreference.Hotkey,
        isRecording: Bool,
        onFocus: @escaping () -> Void,
        onReset: @escaping () -> Void
    ) -> some View {
        HStack(alignment: .center, spacing: 12) {
            Text(titleKey)
                .font(.body)
                .foregroundStyle(.secondary)
            Spacer()

            HStack(spacing: 8) {
                Text(isRecording ? String(localized: "Press a shortcut…") : HotkeyPreference.displayString(for: hotkey))
                    .font(.system(.body, design: .rounded))
                    .foregroundStyle(isRecording ? .primary : .primary)
                Spacer()
                Button(action: onReset) {
                    Image(systemName: "arrow.counterclockwise")
                        .foregroundStyle(.secondary)
                }
                .buttonStyle(.plain)
                .help(Text("Reset Shortcut"))
            }
            .padding(.horizontal, 10)
            .padding(.vertical, 8)
            .background(
                RoundedRectangle(cornerRadius: 8, style: .continuous)
                    .fill(Color(nsColor: .controlBackgroundColor))
            )
            .overlay(
                RoundedRectangle(cornerRadius: 8, style: .continuous)
                    .strokeBorder(isRecording ? Color.accentColor : Color(nsColor: .separatorColor), lineWidth: isRecording ? 2 : 1)
            )
            .contentShape(Rectangle())
            .onTapGesture(perform: onFocus)
            .frame(width: 220, alignment: .trailing)
        }
    }
}
