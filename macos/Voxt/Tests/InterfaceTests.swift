import SwiftUI
import AppKit
import Carbon
import ApplicationServices

// This executable dispatches Carbon events only to its own application target.
// Never synthesize system keyboard events, read the pasteboard or open the mic.
@main
@MainActor
struct InterfaceTests {
    static func send(_ kind: Int) {
        var ev: EventRef?
        precondition(CreateEvent(nil, OSType(kEventClassKeyboard), UInt32(kind), GetCurrentEventTime(),
                                 UInt32(kEventAttributeNone), &ev) == noErr)
        defer { ReleaseEvent(ev) }
        var id = EventHotKeyID(signature: 0x56584c43, id: 1)
        precondition(SetEventParameter(ev, EventParamName(kEventParamDirectObject),
                                      EventParamType(typeEventHotKeyID),
                                      MemoryLayout<EventHotKeyID>.size, &id) == noErr)
        precondition(SendEventToEventTarget(ev, GetApplicationEventTarget()) == noErr)
    }

    static func snapshot<V: View>(_ root: V, name: String, width: CGFloat, height: CGFloat, dark: Bool = false) throws {
        let bounds = NSRect(x: 0, y: 0, width: width, height: height)
        let window = NSWindow(contentRect: bounds, styleMask: [.borderless], backing: .buffered, defer: false)
        window.appearance = NSAppearance(named: dark ? .darkAqua : .aqua)
        window.isReleasedWhenClosed = false
        window.isOpaque = false
        window.backgroundColor = .clear
        let view = NSHostingView(rootView: root.frame(width: width, height: height))
        window.contentView = view
        view.frame = bounds
        view.layoutSubtreeIfNeeded()
        RunLoop.main.run(until: Date(timeIntervalSinceNow: 0.5))
        view.displayIfNeeded()
        guard let bitmap = view.bitmapImageRepForCachingDisplay(in: bounds) else { fatalError("bitmap") }
        view.cacheDisplay(in: bounds, to: bitmap)
        guard let png = bitmap.representation(using: .png, properties: [:]) else { fatalError("png") }
        let out = URL(fileURLWithPath: CommandLine.arguments[1]).appendingPathComponent(name + ".png")
        try png.write(to: out)
        window.close()
    }

    static func testFn(manager: HotkeyManager) throws {
        let fn = UInt16(kVK_Function)
        func receive(_ type: CGEventType, _ code: UInt16, _ flags: CGEventFlags) {
            let event = CGEvent(keyboardEventSource: nil, virtualKey: code, keyDown: type != .keyUp)!
            event.type = type
            event.flags = flags
            manager.receive(type, event)
        }
        func down() { receive(.flagsChanged, fn, .maskSecondaryFn) }
        func up() { receive(.flagsChanged, fn, []) }
        // No system event is posted. Drive the same callback the tap uses.
        up()
        down()
        down()
        receive(.flagsChanged, 179, .maskSecondaryFn)
        receive(.keyDown, 179, .maskSecondaryFn)
        receive(.keyUp, 179, .maskSecondaryFn)
        up()
        up()
        for other in [kVK_Delete, kVK_UpArrow, kVK_F1, kVK_ANSI_A] {
            down()
            receive(.keyDown, UInt16(other), .maskSecondaryFn)
            receive(.keyUp, UInt16(other), .maskSecondaryFn)
            up()
        }
        down()
        receive(.flagsChanged, UInt16(kVK_Shift), [.maskSecondaryFn, .maskShift])
        receive(.flagsChanged, UInt16(kVK_Shift), .maskSecondaryFn)
        up()
        receive(.flagsChanged, fn, [.maskSecondaryFn, .maskCommand])
        up()
        down()
        receive(.tapDisabledByTimeout, 0, [])
        up()
        down()
        up()
        RunLoop.main.run(until: Date(timeIntervalSinceNow: 0.05))
        var gesture = FnGesture()
        precondition(gesture.flagsChanged(key: fn, flags: .maskSecondaryFn, trigger: .longPress) == .armHold)
        gesture.otherKey(UInt16(kVK_Delete))
        precondition(gesture.holdElapsed() == .none)
        precondition(gesture.flagsChanged(key: fn, flags: [], trigger: .longPress) == .none)
        precondition(gesture.flagsChanged(key: fn, flags: .maskSecondaryFn, trigger: .longPress) == .armHold)
        precondition(gesture.holdElapsed() == .start)
        precondition(gesture.flagsChanged(key: fn, flags: [], trigger: .longPress) == .stop)
        print("PASS  Fn tap, Globe companion events, Fn chords, hold mode and disabled-tap recovery")
    }

    static func testSelection() throws {
        guard AXIsProcessTrusted() else {
            print("SKIP  no Accessibility permission for the test command")
            return
        }
        let child = Process()
        child.executableURL = URL(fileURLWithPath: CommandLine.arguments[2])
        try child.run()
        defer { if child.isRunning { child.terminate() } }
        let target = AXUIElementCreateApplication(child.processIdentifier)
        func field(_ element: AXUIElement, depth: Int) -> AXUIElement? {
            guard depth < 8 else { return nil }
            var role: CFTypeRef?
            _ = AXUIElementCopyAttributeValue(element, kAXRoleAttribute as CFString, &role)
            if (role as? String) == kAXTextAreaRole { return element }
            var children: CFTypeRef?
            _ = AXUIElementCopyAttributeValue(element, kAXChildrenAttribute as CFString, &children)
            guard let list = children as? [AXUIElement] else { return nil }
            for item in list {
                if let found = field(item, depth: depth + 1) { return found }
            }
            return nil
        }
        for _ in 0..<50 {
            if let element = field(target, depth: 0) {
                var pid: pid_t = 0
                precondition(AXUIElementGetPid(element, &pid) == .success && child.isRunning &&
                             pid == child.processIdentifier)
                guard var insertion = TextDelivery.InlineInsertion(field: element) else {
                    fatalError("no test caret")
                }
                var stale = insertion
                precondition(insertion.append("Local", to: element) == .inserted)
                precondition(stale.append("Error", to: element) == .unsafe)
                precondition(insertion.append("Local", to: element) == .inserted)
                precondition(insertion.append("Edit", to: element) == .unsafe)
                precondition(insertion.append("Local dictation", to: element) == .inserted)
                child.waitUntilExit()
                precondition(child.terminationStatus == 0)
                print("PASS  streamed into an isolated NSTextView, rejected stale carets and duplicates without the clipboard")
                return
            }
            RunLoop.main.run(until: Date(timeIntervalSinceNow: 0.05))
        }
        fatalError("The isolated text field was unavailable")
    }

    static func main() throws {
        _ = NSApplication.shared
        NSApp.setActivationPolicy(.prohibited)
        try testSelection()
        HotkeyPreference.registerDefaults()
        let manager = HotkeyManager()
        var events: [Bool] = []
        manager.onKeyDown = { events.append(true) }
        manager.onKeyUp = { events.append(false) }
        manager.register()
        let key = HotkeyPreference.displayString(for: HotkeyPreference.load())
        precondition(HotkeyPreference.loadTriggerMode() == .tap && key == "Fn")
        if manager.registered {
            print("PASS  installed the Fn session tap using existing test-process permission")
        } else {
            print("SKIP  test process lacks Accessibility. No permission prompt was requested.")
        }
        defer { manager.stop() }
        try testFn(manager: manager)
        precondition(manager.lastFnTrigger != nil)
        precondition(events == [true, true], "two plain Fn taps must produce exactly two toggles")
        events.removeAll()
        manager.register(.init(keyCode: UInt16(kVK_Space), modifiers: [.control, .option]))
        if manager.registered {
            send(kEventHotKeyPressed)
            send(kEventHotKeyPressed)
            send(kEventHotKeyReleased)
            send(kEventHotKeyPressed)
            send(kEventHotKeyReleased)
            precondition(events == [true, false, true, false])
            print("PASS  alternate Carbon shortcut press/release and repeat suppression")
        }
        manager.register()
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent("VoxtUI-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: folder) }
        let history = TranscriptionHistoryStore(home: folder)
        let draft = try DictationDraft.start(in: folder)
        let transcript = Transcript(id: draft.id, createdAt: draft.createdAt,
                                    text: "It is nice out. Let us walk in the park", duration: 4.12, missing: 0)
        try history.commit(transcript, draft: draft, interrupted: true)
        let navigation = SettingsNavigation()
        for tab in SettingsTab.allCases {
            navigation.tab = tab
            let view = SettingsView(historyStore: history, navigation: navigation).environmentObject(manager)
            try snapshot(view, name: tab.rawValue, width: 760, height: 560, dark: tab == .history)
        }
        try snapshot(WaveformView(audioLevel: 0.83, isRecording: true, transcribedText: transcript.text,
                                  seconds: 83), name: "listening", width: 340, height: 120)
        try snapshot(WaveformView(audioLevel: 0, isRecording: false, transcribedText: "", isCompleting: true,
                                  message: "Copied. Press ⌘V to paste."), name: "done", width: 340, height: 100)
        print("PASS  rendered settings, hotkeys, history, about and overlays without using the microphone")
    }
}
