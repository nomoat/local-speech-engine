import AppKit
import ApplicationServices
import OSLog

/// Capture the destination before showing the non-activating recording panel.
/// Recovered sessions have no target and never enter the delivery path.
@MainActor
final class TextDelivery {
    /// How each dictation reached its destination, and what had the focus.
    /// Never the text.
    private static let log = Logger(subsystem: "com.nomoat.VoxtLocal", category: "delivery")
    let pid: pid_t?
    private var original: AXUIElement?
    private var insertion: InlineInsertion?
    private var moved = false

    /// Never read or replace the user's existing text. A streaming update
    /// may only append to our last insertion, at the expected UTF-16 offset.
    /// A cancel may take that insertion back, and the second pass may
    /// exchange the end of it when an utterance gets its final text, after a
    /// check that the text before the caret is exactly what this session sent.
    /// Some applications answer success to a write and ignore it. A write
    /// counts only when the caret moved by exactly its length.
    struct InlineInsertion {
        enum Result { case inserted, unsupported, unsafe }
        private(set) var sent = ""
        private var caret: Int

        init?(field: AXUIElement) {
            guard let offset = Self.offset(field) else { return nil }
            caret = offset
        }

        static func selection(_ field: AXUIElement) -> CFRange? {
            var object: CFTypeRef?
            guard AXUIElementCopyAttributeValue(field, kAXSelectedTextRangeAttribute as CFString,
                                                &object) == .success, let object,
                  CFGetTypeID(object) == AXValueGetTypeID() else { return nil }
            let value = unsafeBitCast(object, to: AXValue.self)
            var range = CFRange()
            guard AXValueGetType(value) == .cfRange, AXValueGetValue(value, .cfRange, &range),
                  range.location >= 0, range.length >= 0 else { return nil }
            return range
        }

        @MainActor
        mutating func append(_ text: String, to field: AXUIElement) -> Result {
            guard text.utf8.starts(with: sent.utf8), Self.offset(field) == caret else { return .unsafe }
            let suffix = String(decoding: text.utf8.dropFirst(sent.utf8.count), as: UTF8.self)
            if suffix.isEmpty { return .inserted }
            switch TextDelivery.replaceSelection(field, text: suffix) {
            case .success:
                let now = Self.offset(field)
                if now == caret + suffix.utf16.count {
                    caret += suffix.utf16.count
                    sent = text
                    return .inserted
                }
                return now == caret && sent.isEmpty ? .unsupported : .unsafe
            case .attributeUnsupported, .notImplemented:
                return sent.isEmpty ? .unsupported : .unsafe
            default:
                // A timeout can mean the text was already inserted.
                return .unsafe
            }
        }

        @MainActor
        mutating func retract(from field: AXUIElement) -> Bool { replace(with: "", in: field) }

        /// Exchange what this session typed for `text`. Only the part after
        /// their common start is written, so the final text of the latest
        /// utterance leaves the earlier ones alone. False leaves the typed
        /// text as it is, or reports a write that the field did not confirm.
        @MainActor
        mutating func replace(with text: String, in field: AXUIElement) -> Bool {
            let same = zip(sent.unicodeScalars, text.unicodeScalars).prefix { $0 == $1 }.count
            func rest(_ whole: String) -> String {
                var view = String.UnicodeScalarView()
                view.append(contentsOf: whole.unicodeScalars.dropFirst(same))
                return String(view)
            }
            let old = rest(sent), new = rest(text)
            let length = old.utf16.count
            guard length > 0, caret >= length, Self.offset(field) == caret else { return false }
            func select(_ location: Int, _ length: Int) -> Bool {
                var range = CFRange(location: location, length: length)
                guard let value = AXValueCreate(.cfRange, &range) else { return false }
                return AXUIElementSetAttributeValue(field, kAXSelectedTextRangeAttribute as CFString,
                                                    value) == .success
            }
            guard select(caret - length, length) else { return false }
            var selected: CFTypeRef?
            guard AXUIElementCopyAttributeValue(field, kAXSelectedTextAttribute as CFString,
                                                &selected) == .success, selected as? String == old,
                  TextDelivery.replaceSelection(field, text: new) == .success else {
                _ = select(caret, 0)
                return false
            }
            caret += new.utf16.count - length
            sent = text
            return Self.offset(field) == caret
        }

        private static func offset(_ field: AXUIElement) -> Int? {
            guard let range = selection(field), range.length == 0 else { return nil }
            return range.location
        }
    }

    init() {
        pid = NSWorkspace.shared.frontmostApplication?.processIdentifier
    }

    /// The user left the application, or the session stopped. Type nothing
    /// more. `deliver` then leaves the text on the clipboard.
    func leave() { moved = true }

    /// Cross-process Accessibility queries can be slow. Start the microphone
    /// first, then check that the same application still owns the focus.
    func prepare(inline: Bool) {
        guard let pid, pid == NSWorkspace.shared.frontmostApplication?.processIdentifier else {
            moved = true
            return
        }
        original = AXIsProcessTrusted() ? Self.focusedInput() : nil
        if inline, let field = original, valid(field), !Self.isWeb(field), Self.isTextInput(field) {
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
        if let sent = insertion?.sent, !text.utf8.starts(with: sent.utf8) {
            // An utterance got its final text, and its streaming text is
            // already in the field.
            if insertion?.replace(with: text, in: field) != true { moved = true }
            return
        }
        switch insertion?.append(text, to: field) {
        case .unsafe: moved = true
        case .unsupported: insertion = nil
        default: break
        }
    }

    func retract() {
        guard !moved, let original, NSWorkspace.shared.frontmostApplication?.processIdentifier == pid,
              let field = Self.focusedInput(), CFEqual(original, field), valid(field) else { return }
        _ = insertion?.retract(from: field)
    }

    /// The second pass rewrote text that is already in the field.
    private func revise(_ text: String) -> Bool {
        guard !moved, let original, NSWorkspace.shared.frontmostApplication?.processIdentifier == pid,
              let field = Self.focusedInput(), CFEqual(original, field), valid(field) else { return false }
        return insertion?.replace(with: text, in: field) ?? false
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

    /// Text that did not certainly reach the field goes to the clipboard, so
    /// one ⌘V is always enough.
    func deliver(_ text: String, copyIfNeeded: Bool) -> String {
        func keep(_ reason: String, focus: String = "unknown",
                  _ message: String = "Copied. Press ⌘V to paste.") -> String {
            let copied = copyIfNeeded && Self.copy(text)
            Self.log.notice("delivery=\(copied ? "copy" : "history", privacy: .public) focus=\(focus, privacy: .public) reason=\(reason, privacy: .public)")
            return copied ? message : "Saved in History"
        }
        if let typed = insertion?.sent, !typed.isEmpty, !text.utf8.starts(with: typed.utf8) {
            // The second pass changed text that is already in the field.
            if !revise(text) {
                return moved ? keep("moved", "Typing stopped. Full text copied.")
                    : keep("unrevised", "Live text inserted. Final text copied.")
            }
        } else if insertion != nil {
            // A short utterance may have produced its first text during the
            // drain. Apply exactly the same caret guard as on an earlier update.
            update(text)
        }
        if let insertion {
            if insertion.sent == text {
                Self.log.notice("delivery=inline")
                return "Inserted"
            }
            return insertion.sent.isEmpty ? keep("moved") : keep("moved", "Typing stopped. Full text copied.")
        }
        guard !moved, let pid, pid != getpid(),
              NSWorkspace.shared.frontmostApplication?.processIdentifier == pid else { return keep("left") }
        // Nothing was typed yet. The text goes to the input that has the
        // focus now, in the application where the dictation started.
        guard AXIsProcessTrusted() else { return keep("permission") }
        // Target the original process. Never read the old clipboard or
        // synthesize a Return key.
        func paste() -> String {
            guard let source = CGEventSource(stateID: .hidSystemState),
                  let down = CGEvent(keyboardEventSource: source, virtualKey: 0x09, keyDown: true),
                  let up = CGEvent(keyboardEventSource: source, virtualKey: 0x09, keyDown: false),
                  NSWorkspace.shared.frontmostApplication?.processIdentifier == pid,
                  Self.copy(text) else { return keep("paste") }
            down.flags = .maskCommand
            up.flags = .maskCommand
            down.postToPid(pid)
            up.postToPid(pid)
            return "Pasted"
        }
        guard let field = Self.focusedInput(timeout: 0.35) else {
            // Some applications draw their own interface and tell
            // Accessibility nothing about it (WeChat 4). Where the focus is
            // stays unknown, so paste, as the original Voxt always does.
            Self.log.notice("delivery=paste focus=none")
            return paste()
        }
        let role = Self.attribute(field, kAXRoleAttribute) as? String ?? "none"
        guard valid(field) else {
            return keep("invalid", focus: role)
        }
        if [kAXWindowRole, kAXApplicationRole, kAXUnknownRole].contains(role) {
            // The application names only itself or its window: the same case.
            Self.log.notice("delivery=paste focus=\(role, privacy: .public)")
            return paste()
        }
        if !Self.isWeb(field) {
            switch Self.write(text, to: field) {
            case .inserted:
                Self.log.notice("delivery=write focus=\(role, privacy: .public)")
                return "Inserted"
            case .unknown:
                // Never retry a possibly completed insertion.
                return keep("unconfirmed", focus: role, "May be inserted. Full text copied.")
            case .ignored: break
            }
        }
        guard Self.acceptsPaste(field) else {
            // The focus is on something that is known not to take text.
            return keep("readonly", focus: role)
        }
        Self.log.notice("delivery=paste focus=\(role, privacy: .public)")
        return paste()
    }

    enum Write { case inserted, ignored, unknown }

    /// Write at the selection, then check that the selection changed.
    static func write(_ text: String, to field: AXUIElement) -> Write {
        guard let before = InlineInsertion.selection(field) else { return .ignored }
        switch replaceSelection(field, text: text) {
        case .success:
            guard let after = InlineInsertion.selection(field) else { return .unknown }
            return after.location == before.location && after.length == before.length ? .ignored : .inserted
        case .cannotComplete: return .unknown
        default: return .ignored
        }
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

    private static func focusedInput(timeout: Float = 0.10) -> AXUIElement? {
        let systemWide = AXUIElementCreateSystemWide()
        AXUIElementSetMessagingTimeout(systemWide, timeout)
        guard let focusedObject = attribute(systemWide, kAXFocusedUIElementAttribute),
              CFGetTypeID(focusedObject) == AXUIElementGetTypeID() else { return nil }
        let focused = unsafeBitCast(focusedObject, to: AXUIElement.self)
        AXUIElementSetMessagingTimeout(focused, timeout)
        return focused
    }

    static func isTextInput(_ field: AXUIElement) -> Bool {
        if let editable = attribute(field, "AXEditable") as? Bool { return editable }
        guard let role = attribute(field, kAXRoleAttribute) as? String else { return false }
        return [kAXTextFieldRole, kAXTextAreaRole, kAXComboBoxRole, "AXSearchField"].contains(role)
    }

    /// Chrome, Safari and Electron answer success to an Accessibility write
    /// in a page and ignore it. Text for a page always goes through Paste.
    static func isWeb(_ field: AXUIElement) -> Bool {
        var names: CFArray?
        guard AXUIElementCopyAttributeNames(field, &names) == .success,
              let list = names as? [String] else { return false }
        return list.contains("AXDOMIdentifier") || list.contains("AXDOMClassList")
    }

    /// A page editor can put the focus on a group or a text run inside its
    /// editable region.
    static func acceptsPaste(_ field: AXUIElement) -> Bool {
        if isTextInput(field) { return true }
        guard isWeb(field) else { return false }
        var settable = DarwinBoolean(false)
        return attribute(field, "AXHighestEditableAncestor") != nil ||
            AXUIElementIsAttributeSettable(field, kAXSelectedTextAttribute as CFString, &settable) == .success &&
            settable.boolValue
    }
}
