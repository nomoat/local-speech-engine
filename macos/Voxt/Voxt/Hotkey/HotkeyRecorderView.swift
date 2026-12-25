import SwiftUI
import AppKit
import Carbon

struct HotkeyRecorderView: NSViewRepresentable {
    @Binding var keyCode: UInt16
    @Binding var modifiers: NSEvent.ModifierFlags
    @Binding var isRecording: Bool

    func makeNSView(context: Context) -> KeyCaptureView {
        let view = KeyCaptureView()
        view.onKeyCaptured = { keyCode, modifiers in
            self.keyCode = keyCode
            self.modifiers = modifiers
            self.isRecording = false
        }
        view.onCancel = {
            self.isRecording = false
        }
        return view
    }

    func updateNSView(_ nsView: KeyCaptureView, context: Context) {
        nsView.isRecording = isRecording
        if isRecording {
            DispatchQueue.main.async {
                nsView.window?.makeFirstResponder(nsView)
            }
        }
    }
}

final class KeyCaptureView: NSView {
    var onKeyCaptured: ((UInt16, NSEvent.ModifierFlags) -> Void)?
    var onCancel: (() -> Void)?
    var isRecording: Bool = false { didSet { pending = nil } }
    private var pending: HotkeyPreference.SoloKey?

    override var acceptsFirstResponder: Bool { true }

    override func keyDown(with event: NSEvent) {
        guard isRecording else { return }
        pending = nil
        if event.keyCode == UInt16(kVK_Escape) {
            onCancel?()
            return
        }
        let mods = event.modifierFlags.intersection(.hotkeyRelevant)
        guard HotkeyPreference.isSupported(.init(keyCode: event.keyCode, modifiers: mods)) else {
            NSSound.beep()
            return
        }
        onKeyCaptured?(event.keyCode, mods)
    }

    /// Right ⌘ followed by a key is still an ordinary combination, so take a
    /// lone right ⌘ on its release. Fn starts no combination here. Take it on
    /// the press, before the Globe key's companion events arrive.
    override func flagsChanged(with event: NSEvent) {
        guard isRecording else { return }
        let held = event.modifierFlags.intersection(.hotkeyRelevant)
        let released = held.isEmpty && pending?.keyCode == event.keyCode ? pending : nil
        pending = HotkeyPreference.SoloKey.all.first { $0.keyCode == event.keyCode && $0.modifiers == held }
        if let key = pending == .fn ? pending : released {
            pending = nil
            onKeyCaptured?(key.keyCode, key.modifiers)
        }
    }
}
