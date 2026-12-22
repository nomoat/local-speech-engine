import AppKit
import ApplicationServices

/// Capture the destination before showing the non-activating recording panel.
/// Recovered sessions have no target and never enter the delivery path.
@MainActor
final class TextDelivery {
    let pid: pid_t?
    private var original: AXUIElement?
    private var insertion: InlineInsertion?
    private var moved = false

    /// Never read or replace the user's existing text. A streaming update
    /// may only append to our last insertion, at the expected UTF-16 offset.
    struct InlineInsertion {
        enum Result { case inserted, unsupported, unsafe }
        private(set) var sent = ""
        private var caret: Int

        init?(field: AXUIElement) {
            guard let offset = Self.offset(field) else { return nil }
            caret = offset
        }

        @MainActor
        mutating func append(_ text: String, to field: AXUIElement) -> Result {
            guard text.utf8.starts(with: sent.utf8), Self.offset(field) == caret else { return .unsafe }
            let suffix = String(decoding: text.utf8.dropFirst(sent.utf8.count), as: UTF8.self)
            if suffix.isEmpty { return .inserted }
            switch TextDelivery.replaceSelection(field, text: suffix) {
            case .success:
                caret += suffix.utf16.count
                sent = text
                return .inserted
            case .attributeUnsupported, .notImplemented:
                return sent.isEmpty ? .unsupported : .unsafe
            default:
                // A timeout can mean the text was already inserted.
                return .unsafe
            }
        }

        private static func offset(_ field: AXUIElement) -> Int? {
            var object: CFTypeRef?
            guard AXUIElementCopyAttributeValue(field, kAXSelectedTextRangeAttribute as CFString,
                                                &object) == .success, let object,
                  CFGetTypeID(object) == AXValueGetTypeID() else { return nil }
            let value = unsafeBitCast(object, to: AXValue.self)
            var range = CFRange()
            guard AXValueGetType(value) == .cfRange, AXValueGetValue(value, .cfRange, &range),
                  range.length == 0, range.location >= 0 else { return nil }
            return range.location
        }
    }

    init() {
        pid = NSWorkspace.shared.frontmostApplication?.processIdentifier
    }

    /// Cross-process Accessibility queries can be slow. Start the microphone
    /// first, then check that the same application still owns the focus.
    func prepare(inline: Bool) {
        guard let pid, pid == NSWorkspace.shared.frontmostApplication?.processIdentifier else {
            moved = true
            return
        }
        original = AXIsProcessTrusted() ? Self.focusedInput() : nil
        if inline, let field = original, valid(field), Self.hasWritableFocusedInput(field) {
            var settable = DarwinBoolean(false)
            if AXUIElementIsAttributeSettable(field, kAXSelectedTextAttribute as CFString, &settable) == .success,
               settable.boolValue {
                insertion = InlineInsertion(field: field)
            }
        }
    }

    private func valid(_ field: AXUIElement) -> Bool {
        var owner: pid_t = 0
        return pid != getpid() && AXUIElementGetPid(field, &owner) == .success && owner == pid &&
            Self.attribute(field, kAXSubroleAttribute) as? String != kAXSecureTextFieldSubrole
    }

    func update(_ text: String) {
        guard !moved, insertion != nil, !text.isEmpty, insertion?.sent != text else { return }
        guard let original, NSWorkspace.shared.frontmostApplication?.processIdentifier == pid,
              let field = Self.focusedInput(), CFEqual(original, field), valid(field) else {
            moved = true
            return
        }
        switch insertion?.append(text, to: field) {
        case .unsafe: moved = true
        case .unsupported: insertion = nil
        default: break
        }
    }

    static func copy(_ text: String) -> Bool {
        let pasteboard = NSPasteboard.general
        pasteboard.prepareForNewContents(with: .currentHostOnly)
        let item = NSPasteboardItem()
        item.setString(text, forType: .string)
        // Ask clipboard managers that follow the convention to ignore dictation.
        item.setData(Data(), forType: NSPasteboard.PasteboardType("org.nspasteboard.ConcealedType"))
        return pasteboard.writeObjects([item])
    }

    func deliver(_ text: String, copyIfNeeded: Bool) -> String {
        let saved = "Saved in History"
        // A short utterance may have produced its first text during the
        // drain. Apply exactly the same caret guard as on an earlier update.
        if insertion != nil { update(text) }
        if let insertion {
            return insertion.sent == text ? "Inserted" : "Insertion stopped. See History."
        }
        guard !moved else { return saved }
        func manual() -> String {
            if copyIfNeeded && Self.copy(text) { return "Copied. Press ⌘V to paste." }
            return saved
        }
        guard let pid, pid != getpid(),
              NSWorkspace.shared.frontmostApplication?.processIdentifier == pid else { return saved }
        guard AXIsProcessTrusted(), let original else { return manual() }
        guard let field = Self.focusedInput(), CFEqual(original, field) else { return saved }
        guard valid(field) else { return saved }

        switch Self.replaceSelection(field, text: text) {
        case .success: return "Inserted"
        case .cannotComplete: return saved // Never retry a possibly completed insertion.
        default: break
        }
        guard Self.hasWritableFocusedInput(field) else { return manual() }
        // Some editors only support Paste. Target the original process and
        // never read the old clipboard or synthesize a Return key.
        guard let source = CGEventSource(stateID: .hidSystemState),
              let down = CGEvent(keyboardEventSource: source, virtualKey: 0x09, keyDown: true),
              let up = CGEvent(keyboardEventSource: source, virtualKey: 0x09, keyDown: false),
              NSWorkspace.shared.frontmostApplication?.processIdentifier == pid,
              let current = Self.focusedInput(), CFEqual(current, original), Self.copy(text) else { return saved }
        down.flags = .maskCommand
        up.flags = .maskCommand
        down.postToPid(pid)
        up.postToPid(pid)
        return "Sent the paste shortcut"
    }

    static func replaceSelection(_ field: AXUIElement, text: String) -> AXError {
        var settable: DarwinBoolean = false
        guard AXUIElementIsAttributeSettable(field, kAXSelectedTextAttribute as CFString, &settable) == .success,
              settable.boolValue else { return .attributeUnsupported }
        return AXUIElementSetAttributeValue(field, kAXSelectedTextAttribute as CFString, text as CFString)
    }

    private static func attribute(_ element: AXUIElement, _ key: String) -> CFTypeRef? {
        var value: CFTypeRef?
        guard AXUIElementCopyAttributeValue(element, key as CFString, &value) == .success else { return nil }
        return value
    }

    private static func focusedInput() -> AXUIElement? {
        let systemWide = AXUIElementCreateSystemWide()
        AXUIElementSetMessagingTimeout(systemWide, 0.10)
        guard let focusedObject = attribute(systemWide, kAXFocusedUIElementAttribute),
              CFGetTypeID(focusedObject) == AXUIElementGetTypeID() else { return nil }
        let focused = unsafeBitCast(focusedObject, to: AXUIElement.self)
        AXUIElementSetMessagingTimeout(focused, 0.10)
        return focused
    }

    private static func hasWritableFocusedInput(_ field: AXUIElement) -> Bool {
        if let editable = attribute(field, "AXEditable") as? Bool { return editable }
        guard let role = attribute(field, kAXRoleAttribute) as? String else { return false }
        return [kAXTextFieldRole, kAXTextAreaRole, kAXComboBoxRole, "AXSearchField"].contains(role)
    }
}
