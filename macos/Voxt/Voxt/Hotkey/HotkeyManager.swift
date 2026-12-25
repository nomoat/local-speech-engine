import AppKit
import Carbon
import Combine
import ApplicationServices

/// Keep Voxt's session event tap for a modifier pressed alone (Fn, right ⌘).
/// Ordinary combinations use Carbon registration. The tap never swallows,
/// logs or translates keyboard input. Esc and Return are Carbon keys that
/// exist only while a dictation is recording.
@MainActor
final class HotkeyManager: ObservableObject {
    var onKeyDown: (() -> Void)?
    var onKeyUp: (() -> Void)?
    var onCancel: (() -> Void)?
    var onConfirm: (() -> Void)?
    @Published private(set) var registered = false
    @Published private(set) var lastSoloTrigger: Date?
    private(set) var solo: HotkeyPreference.SoloKey?
    private var eventTap: CFMachPort?
    private var runLoopSource: CFRunLoopSource?
    private var gesture = SoloKeyGesture()
    private var holdTimer: DispatchWorkItem?
    private var permissionCheck: Timer?
    private var trigger: HotkeyPreference.TriggerMode = .tap
    private var key: EventHotKeyRef?
    private var sessionKeys: [UInt32: EventHotKeyRef] = [:]
    private var sessionWanted = false
    private var sessionDown: Set<UInt32> = []
    private static let cancelID: UInt32 = 2
    private static let sessionCodes: [UInt32: Int] = [
        cancelID: kVK_Escape, 3: kVK_Return, 4: kVK_ANSI_KeypadEnter
    ]
    private var handler: EventHandlerRef?
    private var pressed = false
    private static let signature: OSType = 0x56584c43 // VXLC

    func register(_ shortcut: HotkeyPreference.Hotkey = HotkeyPreference.load()) {
        unregister()
        guard HotkeyPreference.isSupported(shortcut) else { return }
        trigger = HotkeyPreference.loadTriggerMode()
        if let key = shortcut.solo {
            solo = key
            gesture = SoloKeyGesture(key)
            installTap()
            return
        }
        guard installHandler() else { return }
        var mods: UInt32 = 0
        if shortcut.modifiers.contains(.command) { mods |= UInt32(cmdKey) }
        if shortcut.modifiers.contains(.shift) { mods |= UInt32(shiftKey) }
        if shortcut.modifiers.contains(.control) { mods |= UInt32(controlKey) }
        if shortcut.modifiers.contains(.option) { mods |= UInt32(optionKey) }
        let id = EventHotKeyID(signature: Self.signature, id: 1)
        let status = RegisterEventHotKey(UInt32(shortcut.keyCode), mods, id,
                                         GetApplicationEventTarget(), 0, &key)
        registered = status == noErr
    }

    private func installHandler() -> Bool {
        if handler != nil { return true }
        var types = [
            EventTypeSpec(eventClass: OSType(kEventClassKeyboard), eventKind: UInt32(kEventHotKeyPressed)),
            EventTypeSpec(eventClass: OSType(kEventClassKeyboard), eventKind: UInt32(kEventHotKeyReleased))
        ]
        return InstallEventHandler(GetApplicationEventTarget(), { _, event, context in
            guard let context, let event else { return OSStatus(eventNotHandledErr) }
            var id = EventHotKeyID()
            guard GetEventParameter(event, EventParamName(kEventParamDirectObject),
                                    EventParamType(typeEventHotKeyID), nil,
                                    MemoryLayout<EventHotKeyID>.size, nil, &id) == noErr,
                  id.signature == 0x56584c43 && (1...4).contains(id.id) else {
                return OSStatus(eventNotHandledErr)
            }
            let manager = Unmanaged<HotkeyManager>.fromOpaque(context).takeUnretainedValue()
            let down = GetEventKind(event) == UInt32(kEventHotKeyPressed)
            MainActor.assumeIsolated {
                if id.id == 1 { manager.handle(down: down) } else { manager.handleSessionKey(id.id, down: down) }
            }
            return noErr
        }, 2, &types, Unmanaged.passUnretained(self).toOpaque(), &handler) == noErr
    }

    func handle(down: Bool) {
        guard registered, pressed != down else { return }
        pressed = down
        if down { onKeyDown?() } else { onKeyUp?() }
    }

    /// Esc cancels a dictation and Return finishes it. Carbon consumes a
    /// registered key, so the front application does not also receive it.
    /// Register these keys only while recording. Keep a pressed key through
    /// its release, so holding it cannot repeat into that application.
    func watchSessionKeys(_ on: Bool) {
        sessionWanted = on
        if on {
            guard installHandler() else { return }
            for (id, code) in Self.sessionCodes where sessionKeys[id] == nil {
                var ref: EventHotKeyRef?
                if RegisterEventHotKey(UInt32(code), 0, EventHotKeyID(signature: Self.signature, id: id),
                                       GetApplicationEventTarget(), 0, &ref) == noErr {
                    sessionKeys[id] = ref
                }
            }
        } else {
            for (id, ref) in sessionKeys where !sessionDown.contains(id) {
                UnregisterEventHotKey(ref)
                sessionKeys[id] = nil
            }
        }
    }

    var watchedSessionKeys: Int { sessionKeys.count }

    func handleSessionKey(_ id: UInt32, down: Bool) {
        if down && sessionWanted {
            sessionDown.insert(id)
            if id == Self.cancelID { onCancel?() } else { onConfirm?() }
        } else {
            // A press that arrives after the dictation ended means a release
            // was lost. Give the key back at once.
            sessionDown.remove(id)
            watchSessionKeys(sessionWanted)
        }
    }

    var tapConnected: Bool {
        guard solo != nil, registered, let tap = eventTap else { return false }
        return CFMachPortIsValid(tap) && CGEvent.tapIsEnabled(tap: tap)
    }

    /// A disabled or invalidated tap is different from a denied permission.
    /// Never request new privacy permissions automatically.
    func refreshTap() {
        guard solo != nil else { return }
        let trusted = AXIsProcessTrusted()
        if trusted && !tapConnected || !trusted && eventTap != nil {
            register()
        }
    }

    private func installTap() {
        if AXIsProcessTrusted() {
            var mask: CGEventMask = (1 << CGEventType.flagsChanged.rawValue)
                | (1 << CGEventType.keyDown.rawValue) | (1 << CGEventType.keyUp.rawValue)
                | (1 << NSEvent.EventType.systemDefined.rawValue)
            for button in [CGEventType.leftMouseDown, .rightMouseDown, .otherMouseDown] {
                mask |= 1 << button.rawValue
            }
            if let tap = CGEvent.tapCreate(
                tap: .cgSessionEventTap, place: .headInsertEventTap, options: .defaultTap,
                eventsOfInterest: mask, callback: { _, type, event, context in
                    guard let context else { return Unmanaged.passUnretained(event) }
                    let manager = Unmanaged<HotkeyManager>.fromOpaque(context).takeUnretainedValue()
                    MainActor.assumeIsolated { manager.receive(type, event) }
                    return Unmanaged.passUnretained(event)
                }, userInfo: Unmanaged.passUnretained(self).toOpaque()),
               let source = CFMachPortCreateRunLoopSource(kCFAllocatorDefault, tap, 0) {
                eventTap = tap
                runLoopSource = source
                CFRunLoopAddSource(CFRunLoopGetMain(), source, .commonModes)
                CGEvent.tapEnable(tap: tap, enable: true)
                registered = true
                return
            }
        }
        // Never prompt from launch or a timer. Once the user explicitly grants
        // Accessibility in System Settings, enable the key without another restart.
        permissionCheck = Timer.scheduledTimer(withTimeInterval: 3, repeats: true) { [weak self] timer in
            MainActor.assumeIsolated {
                guard let self else { timer.invalidate(); return }
                self.refreshTap()
            }
        }
        permissionCheck?.tolerance = 1
    }

    func receive(_ type: CGEventType, _ event: CGEvent) {
        if type == .tapDisabledByTimeout || type == .tapDisabledByUserInput {
            dispatch(gesture.cancel())
            if let tap = eventTap { CGEvent.tapEnable(tap: tap, enable: true) }
            return
        }
        if type == .flagsChanged {
            let key = UInt16(truncatingIfNeeded: event.getIntegerValueField(.keyboardEventKeycode))
            dispatch(gesture.flagsChanged(key: key, flags: event.flags, trigger: trigger))
        } else if gesture.down {
            // Read only whether the gesture became a chord. Ignore Globe's
            // companion key events. No key data leaves this callback.
            if type == .keyDown || type == .keyUp {
                gesture.otherKey(UInt16(truncatingIfNeeded: event.getIntegerValueField(.keyboardEventKeycode)))
            } else if type == .leftMouseDown || type == .rightMouseDown || type == .otherMouseDown {
                gesture.otherKey(nil)
            } else if type.rawValue == NSEvent.EventType.systemDefined.rawValue,
                      NSEvent(cgEvent: event)?.subtype.rawValue == 8 {
                // Media keys (NX_SUBTYPE_AUX_CONTROL_BUTTONS) count as chords.
                // Unrelated system notifications must not cancel a plain tap.
                gesture.otherKey(nil)
            }
        }
    }

    private func dispatch(_ action: SoloKeyGesture.Action) {
        if !gesture.down {
            holdTimer?.cancel()
            holdTimer = nil
        }
        switch action {
        case .none: break
        case .armHold:
            let item = DispatchWorkItem { [weak self] in
                guard let self else { return }
                self.dispatch(self.gesture.holdElapsed())
            }
            holdTimer = item
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.2, execute: item)
        case .toggle, .start:
            // Never do UI, disk or microphone work inside an event tap.
            DispatchQueue.main.async { [weak self] in
                self?.lastSoloTrigger = Date()
                self?.onKeyDown?()
            }
        case .stop:
            DispatchQueue.main.async { [weak self] in self?.onKeyUp?() }
        }
    }

    func unregister() {
        solo = nil
        lastSoloTrigger = nil
        permissionCheck?.invalidate()
        permissionCheck = nil
        holdTimer?.cancel()
        holdTimer = nil
        if let tap = eventTap {
            CGEvent.tapEnable(tap: tap, enable: false)
            CFMachPortInvalidate(tap)
        }
        if let source = runLoopSource { CFRunLoopRemoveSource(CFRunLoopGetMain(), source, .commonModes) }
        eventTap = nil
        runLoopSource = nil
        gesture = SoloKeyGesture()

        if let key { UnregisterEventHotKey(key) }
        key = nil
        registered = false
        pressed = false
    }

    func stop() {
        unregister()
        sessionDown.removeAll()
        watchSessionKeys(false)
        if let handler { RemoveEventHandler(handler) }
        handler = nil
    }
}
