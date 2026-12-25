import AppKit
import Carbon

struct HotkeyPreference {
    enum TriggerMode: String, CaseIterable, Identifiable {
        case longPress
        case tap

        var id: String { rawValue }

        var title: String {
            switch self {
            case .longPress: return String(localized: "Hold to talk")
            case .tap: return String(localized: "Press to start and stop")
            }
        }
    }

    /// A modifier key that starts dictation when pressed alone. It sends no
    /// key-down event, so Carbon cannot register it and cannot tell left from
    /// right. The session event tap watches it instead.
    struct SoloKey: Equatable {
        let keyCode: UInt16
        let modifiers: NSEvent.ModifierFlags
        let title: String
        /// Set while this physical key is down.
        let held: CGEventFlags
        /// Any of these makes the press part of a chord.
        let others: CGEventFlags

        static let fn = SoloKey(
            keyCode: UInt16(kVK_Function), modifiers: [.function], title: "Fn",
            held: .maskSecondaryFn,
            others: [.maskCommand, .maskAlternate, .maskControl, .maskShift])
        static let rightCommand = SoloKey(
            keyCode: UInt16(kVK_RightCommand), modifiers: [.command], title: "Right ⌘",
            held: CGEventFlags(rawValue: UInt64(NX_DEVICERCMDKEYMASK)),
            others: [.maskAlternate, .maskControl, .maskShift, .maskSecondaryFn,
                     CGEventFlags(rawValue: UInt64(NX_DEVICELCMDKEYMASK))])
        static let all = [fn, rightCommand]
    }

    struct Hotkey: Equatable {
        let keyCode: UInt16
        let modifiers: NSEvent.ModifierFlags
        var solo: SoloKey? {
            SoloKey.all.first { $0.keyCode == keyCode && $0.modifiers == modifiers }
        }
    }

    static let defaultKeyCode: UInt16 = UInt16(kVK_Function)
    static let defaultModifiers: NSEvent.ModifierFlags = [.function]
    static let defaultTriggerMode: TriggerMode = .tap

    static func isSupported(_ hotkey: Hotkey) -> Bool {
        hotkey.solo != nil || !hotkey.modifiers.intersection([.control, .command, .option]).isEmpty &&
            !hotkey.modifiers.contains(.function) && hotkey.keyCode < 128
    }

    static func registerDefaults() {
        UserDefaults.standard.register(defaults: [
            AppPreferenceKey.hotkeyKeyCode: Int(defaultKeyCode),
            AppPreferenceKey.hotkeyModifiers: Int(defaultModifiers.rawValue),
            AppPreferenceKey.hotkeyTriggerMode: defaultTriggerMode.rawValue
        ])
    }

    static func load() -> Hotkey {
        let defaults = UserDefaults.standard
        let keyCodeValue = defaults.object(forKey: AppPreferenceKey.hotkeyKeyCode) as? Int
        let modifiersValue = defaults.object(forKey: AppPreferenceKey.hotkeyModifiers) as? Int

        let keyCode = UInt16(exactly: keyCodeValue ?? Int(defaultKeyCode)) ?? defaultKeyCode
        let modifiersRaw = modifiersValue ?? Int(defaultModifiers.rawValue)
        let modifiers = NSEvent.ModifierFlags(rawValue: UInt(clamping: modifiersRaw)).intersection(.hotkeyRelevant)

        return Hotkey(keyCode: keyCode, modifiers: modifiers)
    }

    static func loadTriggerMode() -> TriggerMode {
        let raw = UserDefaults.standard.string(forKey: AppPreferenceKey.hotkeyTriggerMode)
        return TriggerMode(rawValue: raw ?? "") ?? defaultTriggerMode
    }

    static func displayString(for hotkey: Hotkey) -> String {
        if let solo = hotkey.solo { return solo.title }
        let symbols = modifierSymbols(for: hotkey.modifiers)
        let key = keyCodeDisplayString(hotkey.keyCode)
        return symbols + key
    }

    static func modifierSymbols(for modifiers: NSEvent.ModifierFlags) -> String {
        var text = ""
        if modifiers.contains(.control) { text += "⌃" }
        if modifiers.contains(.option) { text += "⌥" }
        if modifiers.contains(.shift) { text += "⇧" }
        if modifiers.contains(.command) { text += "⌘" }
        return text
    }

    static func keyCodeDisplayString(_ keyCode: UInt16) -> String {
        switch Int(keyCode) {
        case kVK_Space: return "Space"
        case kVK_Return: return "Return"
        case kVK_Escape: return "Esc"
        case kVK_Delete: return "Delete"
        case kVK_Tab: return "Tab"
        case kVK_LeftArrow: return "←"
        case kVK_RightArrow: return "→"
        case kVK_UpArrow: return "↑"
        case kVK_DownArrow: return "↓"
        default:
            break
        }

        if let translated = translateKeyCode(keyCode), !translated.isEmpty {
            return translated.uppercased()
        }
        return "Key \(keyCode)"
    }

    private static func translateKeyCode(_ keyCode: UInt16) -> String? {
        guard let source = TISCopyCurrentKeyboardLayoutInputSource()?.takeRetainedValue(),
              let layoutData = TISGetInputSourceProperty(source, kTISPropertyUnicodeKeyLayoutData)
        else {
            return nil
        }

        let data = unsafeBitCast(layoutData, to: CFData.self)
        var deadKeyState: UInt32 = 0
        var length = 0
        var chars = [UniChar](repeating: 0, count: 4)

        let status: OSStatus = (data as Data).withUnsafeBytes { rawBuffer in
            guard let base = rawBuffer.bindMemory(to: UCKeyboardLayout.self).baseAddress else {
                return OSStatus(kUCKeyTranslateNoDeadKeysBit)
            }

            return UCKeyTranslate(
                base,
                keyCode,
                UInt16(kUCKeyActionDisplay),
                0,
                UInt32(LMGetKbdType()),
                OptionBits(kUCKeyTranslateNoDeadKeysBit),
                &deadKeyState,
                chars.count,
                &length,
                &chars
            )
        }

        guard status == noErr else { return nil }
        return String(utf16CodeUnits: chars, count: length)
    }
}

extension NSEvent.ModifierFlags {
    static let hotkeyRelevant: NSEvent.ModifierFlags = [.command, .option, .control, .shift, .function]
}
