import SwiftUI
import AppKit
import Carbon
import ApplicationServices

// This executable dispatches Carbon events only to its own application target.
// Never synthesize system keyboard events, read the pasteboard or open the mic.
@main
@MainActor
struct InterfaceTests {
    static func send(_ kind: Int, id key: UInt32 = 1) {
        var ev: EventRef?
        precondition(CreateEvent(nil, OSType(kEventClassKeyboard), UInt32(kind), GetCurrentEventTime(),
                                 UInt32(kEventAttributeNone), &ev) == noErr)
        defer { ReleaseEvent(ev) }
        var id = EventHotKeyID(signature: 0x56584c43, id: key)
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

    /// The preview grows with the text to at least ten lines, then keeps the
    /// newest lines. The panel has room for it at both screen positions.
    static func testPreview() throws {
        func height(_ text: String) -> CGFloat {
            let view = NSHostingView(rootView: WaveformView(audioLevel: 0, isRecording: true,
                                                            transcribedText: text).fixedSize())
            view.layoutSubtreeIfNeeded()
            return view.fittingSize.height
        }
        func lines(_ count: Int) -> String { (1...count).map { "Line \($0)" }.joined(separator: "\n") }
        let one = height(lines(1)), ten = height(lines(10)), many = height(lines(60))
        precondition(ten >= one + 9 * 16, "ten lines must all show: \(one) \(ten)")
        precondition(many >= ten && many == height(lines(200)), "the preview stops growing: \(ten) \(many)")
        let bubble = WaveformView.previewHeight + 60
        precondition(many <= bubble && bubble + RecordingOverlayWindow.bubbleInset <= RecordingOverlayWindow.size.height,
                     "the panel must hold the full preview: \(many)")
        precondition(WaveformView.previewWidth + 40 < RecordingOverlayWindow.size.width)

        precondition(OverlayState.tail("It is nice out") == "It is nice out")
        let long = String(repeating: "It is nice out. Let us walk in the park. ", count: 150)
        let cut = OverlayState.tail(long), next = OverlayState.tail(long + "OK")
        precondition(cut.count >= 1_500 && cut.count < 2_000 && long.hasSuffix(cut))
        precondition(next == cut + "OK", "new words must not move the start of the preview")

        let sample = String(repeating: "It is nice out. Let us walk in the park. ", count: 40) + "This is the latest sentence."
        try snapshot(WaveformView(audioLevel: 0.6, isRecording: true, transcribedText: sample, seconds: 245),
                     name: "listening-long", width: 600, height: 340)
        let three = "It is nice out. Let us walk in the park. Turn on the reminder for tomorrow’s meeting. AI is changing how we live. " +
            "It is nice out. Let us walk in the park. Turn on the reminder for tomorrow’s meeting. AI is changing how we live. " +
            "It is nice out. Let us walk in the park. "
        try snapshot(WaveformView(audioLevel: 0.83, isRecording: true, transcribedText: three, seconds: 83),
                     name: "listening-lines", width: 600, height: 150)
        let state = OverlayState()
        state.isRecording = true
        state.audioLevel = 0.6
        state.seconds = 245
        state.transcribedText = sample
        for position in OverlayPosition.allCases {
            let panel = RecordingOverlayWindow()
            panel.place(state: state, position: position)
            guard let view = panel.contentView else { fatalError("panel content") }
            precondition(panel.frame.size == RecordingOverlayWindow.size)
            view.layoutSubtreeIfNeeded()
            RunLoop.main.run(until: Date(timeIntervalSinceNow: 0.8))
            view.displayIfNeeded()
            guard let bitmap = view.bitmapImageRepForCachingDisplay(in: view.bounds) else { fatalError("bitmap") }
            view.cacheDisplay(in: view.bounds, to: bitmap)
            guard let png = bitmap.representation(using: .png, properties: [:]) else { fatalError("png") }
            try png.write(to: URL(fileURLWithPath: CommandLine.arguments[1])
                .appendingPathComponent("panel-\(position.rawValue).png"))
            panel.hide()
        }
        print("PASS  preview shows 10 lines, stops at \(Int(many)) pt, keeps the newest text, fits the panel")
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
        var gesture = SoloKeyGesture()
        precondition(gesture.flagsChanged(key: fn, flags: .maskSecondaryFn, trigger: .longPress) == .armHold)
        gesture.otherKey(UInt16(kVK_Delete))
        precondition(gesture.holdElapsed() == .none)
        precondition(gesture.flagsChanged(key: fn, flags: [], trigger: .longPress) == .none)
        precondition(gesture.flagsChanged(key: fn, flags: .maskSecondaryFn, trigger: .longPress) == .armHold)
        precondition(gesture.holdElapsed() == .start)
        precondition(gesture.flagsChanged(key: fn, flags: [], trigger: .longPress) == .stop)
        print("PASS  Fn tap, Globe companion events, Fn chords, hold mode and disabled-tap recovery")
    }

    static func testRightCommand(manager: HotkeyManager) {
        let key = UInt16(kVK_RightCommand)
        let other = UInt16(kVK_Command)
        let right = CGEventFlags(rawValue: CGEventFlags.maskCommand.rawValue | UInt64(NX_DEVICERCMDKEYMASK))
        let left = CGEventFlags(rawValue: CGEventFlags.maskCommand.rawValue | UInt64(NX_DEVICELCMDKEYMASK))
        func receive(_ type: CGEventType, _ code: UInt16, _ flags: CGEventFlags) {
            let event = CGEvent(keyboardEventSource: nil, virtualKey: code, keyDown: type != .keyUp)!
            event.type = type
            event.flags = flags
            manager.receive(type, event)
        }
        func down() { receive(.flagsChanged, key, right) }
        func up() { receive(.flagsChanged, key, []) }
        down()
        up()
        down()
        receive(.keyDown, UInt16(kVK_ANSI_C), right)
        receive(.keyUp, UInt16(kVK_ANSI_C), right)
        up()
        down()
        let click = CGEvent(mouseEventSource: nil, mouseType: .leftMouseDown,
                            mouseCursorPosition: .zero, mouseButton: .left)!
        manager.receive(.leftMouseDown, click)
        up()
        receive(.flagsChanged, other, left)
        receive(.flagsChanged, other, [])
        receive(.flagsChanged, other, left)
        receive(.flagsChanged, key, left.union(right))
        receive(.flagsChanged, key, left)
        receive(.flagsChanged, other, [])
        down()
        receive(.flagsChanged, other, left.union(right))
        receive(.flagsChanged, other, right)
        up()
        down()
        receive(.flagsChanged, UInt16(kVK_Shift), right.union(.maskShift))
        receive(.flagsChanged, UInt16(kVK_Shift), right)
        up()
        down()
        up()
        RunLoop.main.run(until: Date(timeIntervalSinceNow: 0.05))
        var gesture = SoloKeyGesture(.rightCommand)
        precondition(gesture.flagsChanged(key: key, flags: right, trigger: .longPress) == .armHold)
        precondition(gesture.holdElapsed() == .start)
        precondition(gesture.flagsChanged(key: key, flags: [], trigger: .longPress) == .stop)
        print("PASS  right ⌘ tap and hold, ignored ⌘ chords, ⌘-click, left ⌘ and both ⌘ keys")
    }

    static func testRecorder() {
        let view = KeyCaptureView()
        var captured: [Int] = []
        view.onKeyCaptured = { code, _ in captured.append(Int(code)) }
        view.isRecording = true
        func event(_ type: NSEvent.EventType, _ code: Int, _ flags: NSEvent.ModifierFlags) -> NSEvent {
            let text = type == .keyDown ? "k" : ""
            return NSEvent.keyEvent(with: type, location: .zero, modifierFlags: flags, timestamp: 0,
                                    windowNumber: 0, context: nil, characters: text,
                                    charactersIgnoringModifiers: text, isARepeat: false, keyCode: UInt16(code))!
        }
        func flags(_ code: Int, _ held: NSEvent.ModifierFlags) { view.flagsChanged(with: event(.flagsChanged, code, held)) }
        flags(kVK_Command, .command)
        flags(kVK_Command, [])
        flags(kVK_RightCommand, .command)
        view.keyDown(with: event(.keyDown, kVK_ANSI_K, .command))
        flags(kVK_RightCommand, [])
        flags(kVK_RightCommand, .command)
        flags(kVK_Shift, [.command, .shift])
        flags(kVK_Shift, .command)
        flags(kVK_RightCommand, [])
        flags(kVK_RightCommand, .command)
        flags(kVK_RightCommand, [])
        flags(kVK_Function, .function)
        flags(kVK_Function, [])
        precondition(captured == [kVK_ANSI_K, kVK_RightCommand, kVK_Function], "\(captured)")
        print("PASS  settings recorder takes ⌘K, a lone right ⌘ and Fn, and ignores a lone left ⌘")
    }

    static func testSessionKeys(manager: HotkeyManager) {
        var canceled = 0
        var confirmed = 0
        manager.onCancel = { canceled += 1 }
        manager.onConfirm = { confirmed += 1 }
        defer { manager.onCancel = nil; manager.onConfirm = nil }
        precondition(manager.watchedSessionKeys == 0)
        manager.watchSessionKeys(true)
        precondition(manager.watchedSessionKeys == 3, "Esc, Return and Enter must register while recording")
        send(kEventHotKeyPressed, id: 2)
        manager.watchSessionKeys(false)
        precondition(canceled == 1 && manager.watchedSessionKeys == 1, "a held Esc stays ours until its release")
        send(kEventHotKeyReleased, id: 2)
        precondition(manager.watchedSessionKeys == 0)
        send(kEventHotKeyPressed, id: 2)
        precondition(canceled == 1, "Esc must do nothing when no dictation is recording")
        for id: UInt32 in [3, 4] {
            manager.watchSessionKeys(true)
            send(kEventHotKeyPressed, id: id)
            manager.watchSessionKeys(false)
            send(kEventHotKeyPressed, id: id)
            precondition(manager.watchedSessionKeys == 0, "a lost release must not keep Return")
        }
        precondition(canceled == 1 && confirmed == 2)
        print("PASS  Esc cancels and Return finishes only while recording, and both keys are given back")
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
        func fields(_ element: AXUIElement, depth: Int, into found: inout [String: AXUIElement]) {
            guard depth < 8 else { return }
            var role: CFTypeRef?
            _ = AXUIElementCopyAttributeValue(element, kAXRoleAttribute as CFString, &role)
            if (role as? String) == kAXTextAreaRole {
                var name: CFTypeRef?
                _ = AXUIElementCopyAttributeValue(element, kAXIdentifierAttribute as CFString, &name)
                found[name as? String ?? ""] = element
                return
            }
            var children: CFTypeRef?
            _ = AXUIElementCopyAttributeValue(element, kAXChildrenAttribute as CFString, &children)
            for item in children as? [AXUIElement] ?? [] { fields(item, depth: depth + 1, into: &found) }
        }
        for _ in 0..<50 {
            var found: [String: AXUIElement] = [:]
            fields(target, depth: 0, into: &found)
            if let element = found["main"], let plain = found["plain"], let deaf = found["deaf"] {
                var pid: pid_t = 0
                precondition(AXUIElementGetPid(element, &pid) == .success && child.isRunning &&
                             pid == child.processIdentifier)
                // A browser page answers success to a write and ignores it.
                guard var ignored = TextDelivery.InlineInsertion(field: deaf) else { fatalError("no deaf caret") }
                precondition(TextDelivery.replaceSelection(deaf, text: "Local") == .success,
                             "the fixture must answer success, as a browser does")
                precondition(ignored.append("Local", to: deaf) == .unsupported && ignored.sent.isEmpty,
                             "an ignored write must not count as typed")
                precondition(TextDelivery.write("Local", to: deaf) == .ignored)
                precondition(TextDelivery.write("Write", to: plain) == .inserted)
                precondition(TextDelivery.isTextInput(plain) && TextDelivery.acceptsPaste(plain) &&
                             !TextDelivery.isWeb(plain))
                guard var insertion = TextDelivery.InlineInsertion(field: element) else {
                    fatalError("no test caret")
                }
                var stale = insertion
                precondition(insertion.append("Local", to: element) == .inserted)
                var early = insertion
                precondition(stale.append("Error", to: element) == .unsafe)
                precondition(insertion.append("Local", to: element) == .inserted)
                precondition(insertion.append("Edit", to: element) == .unsafe)
                precondition(insertion.append("Local dictation", to: element) == .inserted)
                RunLoop.main.run(until: Date(timeIntervalSinceNow: 0.2))
                precondition(!early.replace(with: "Error", in: element), "a stale caret must not replace text")
                precondition(insertion.replace(with: "Local dictation, revised.", in: element) &&
                             insertion.sent == "Local dictation, revised.", "the second-pass text replaces what was typed")
                RunLoop.main.run(until: Date(timeIntervalSinceNow: 0.2))
                precondition(!early.retract(from: element), "a stale caret must not delete text")
                precondition(insertion.retract(from: element))
                precondition(!insertion.retract(from: element))
                child.waitUntilExit()
                precondition(child.terminationStatus == 0)
                print("PASS  streamed into an isolated NSTextView, rejected stale carets and duplicates, replaced it with the second-pass text, took the text back on cancel, without the clipboard")
                print("PASS  a write that the field ignored did not count as typed, and a real write did")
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
        precondition(manager.lastSoloTrigger != nil)
        precondition(events == [true, true], "two plain Fn taps must produce exactly two toggles")
        events.removeAll()
        let rightCommand = HotkeyPreference.Hotkey(keyCode: UInt16(kVK_RightCommand), modifiers: [.command])
        precondition(HotkeyPreference.isSupported(rightCommand) &&
                     HotkeyPreference.displayString(for: rightCommand) == "Right ⌘")
        manager.register(rightCommand)
        testRightCommand(manager: manager)
        precondition(events == [true, true], "two plain right ⌘ taps must produce exactly two toggles")
        events.removeAll()
        testRecorder()
        testSessionKeys(manager: manager)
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
                                  seconds: 83), name: "listening", width: 600, height: 120)
        try testPreview()
        try snapshot(WaveformView(audioLevel: 0, isRecording: false, transcribedText: "", isCompleting: true,
                                  message: "Copied. Press ⌘V to paste."), name: "done", width: 340, height: 100)
        print("PASS  rendered settings, hotkeys, history, about and overlays without using the microphone")
    }
}
