import AppKit
import ApplicationServices

/// Capture the destination before showing the non-activating recording panel.
/// Recovered sessions have no target and never enter the delivery path.
@MainActor
struct TextDelivery {
    let pid: pid_t?
    private let original: AXUIElement?

    init() {
        pid = NSWorkspace.shared.frontmostApplication?.processIdentifier
        original = AXIsProcessTrusted() ? Self.focusedInput() : nil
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
        func manual() -> String {
            if copyIfNeeded && Self.copy(text) { return "Copied. Press ⌘V to paste." }
            return saved
        }
        guard let pid, pid != getpid(),
              NSWorkspace.shared.frontmostApplication?.processIdentifier == pid else { return saved }
        guard AXIsProcessTrusted(), let original else { return manual() }
        guard let field = Self.focusedInput(), CFEqual(original, field) else { return saved }
        var owner: pid_t = 0
        guard AXUIElementGetPid(field, &owner) == .success, owner == pid,
              Self.attribute(field, kAXSubroleAttribute) as? String != kAXSecureTextFieldSubrole else { return saved }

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
        AXUIElementSetMessagingTimeout(systemWide, 0.35)
        guard let focusedObject = attribute(systemWide, kAXFocusedUIElementAttribute),
              CFGetTypeID(focusedObject) == AXUIElementGetTypeID() else { return nil }
        let focused = unsafeBitCast(focusedObject, to: AXUIElement.self)
        AXUIElementSetMessagingTimeout(focused, 0.35)
        return focused
    }

    private static func hasWritableFocusedInput(_ field: AXUIElement) -> Bool {
        if let editable = attribute(field, "AXEditable") as? Bool { return editable }
        guard let role = attribute(field, kAXRoleAttribute) as? String else { return false }
        return [kAXTextFieldRole, kAXTextAreaRole, kAXComboBoxRole, "AXSearchField"].contains(role)
    }
}
