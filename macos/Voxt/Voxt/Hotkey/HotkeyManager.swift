import AppKit
import Carbon
import Combine
import ApplicationServices

/// Keep Voxt's session event tap for standalone Fn. Ordinary combinations
/// use Carbon registration. Never swallow, log or translate keyboard input.
@MainActor
final class HotkeyManager: ObservableObject {
    var onKeyDown: (() -> Void)?
    var onKeyUp: (() -> Void)?
    @Published private(set) var registered = false
    @Published private(set) var lastFnTrigger: Date?
    private var watchingFn = false
    private var eventTap: CFMachPort?
    private var runLoopSource: CFRunLoopSource?
    private var gesture = FnGesture()
    private var holdTimer: DispatchWorkItem?
    private var permissionCheck: Timer?
    private var trigger: HotkeyPreference.TriggerMode = .tap
    private var key: EventHotKeyRef?
    private var handler: EventHandlerRef?
    private var pressed = false
    private static let signature: OSType = 0x56584c43 // VXLC

    func register(_ shortcut: HotkeyPreference.Hotkey = HotkeyPreference.load()) {
        unregister()
        guard HotkeyPreference.isSupported(shortcut) else { return }
        trigger = HotkeyPreference.loadTriggerMode()
        if shortcut.fnOnly {
            watchingFn = true
            installFnTap()
            return
        }
        if handler == nil {
            var types = [
                EventTypeSpec(eventClass: OSType(kEventClassKeyboard), eventKind: UInt32(kEventHotKeyPressed)),
                EventTypeSpec(eventClass: OSType(kEventClassKeyboard), eventKind: UInt32(kEventHotKeyReleased))
            ]
            let status = InstallEventHandler(GetApplicationEventTarget(), { _, event, context in
                guard let context, let event else { return OSStatus(eventNotHandledErr) }
                var id = EventHotKeyID()
                guard GetEventParameter(event, EventParamName(kEventParamDirectObject),
                                        EventParamType(typeEventHotKeyID), nil,
                                        MemoryLayout<EventHotKeyID>.size, nil, &id) == noErr,
                      id.signature == 0x56584c43 && id.id == 1 else {
                    return OSStatus(eventNotHandledErr)
                }
                let manager = Unmanaged<HotkeyManager>.fromOpaque(context).takeUnretainedValue()
                let down = GetEventKind(event) == UInt32(kEventHotKeyPressed)
                MainActor.assumeIsolated { manager.handle(down: down) }
                return noErr
            }, 2, &types, Unmanaged.passUnretained(self).toOpaque(), &handler)
            guard status == noErr else { return }
        }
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

    func handle(down: Bool) {
        guard registered, pressed != down else { return }
        pressed = down
        if down { onKeyDown?() } else { onKeyUp?() }
    }

    var fnConnected: Bool {
        guard watchingFn, registered, let tap = eventTap else { return false }
        return CFMachPortIsValid(tap) && CGEvent.tapIsEnabled(tap: tap)
    }

    /// A disabled or invalidated tap is different from a denied permission.
    /// Never request new privacy permissions automatically.
    func refreshFnConnection() {
        guard watchingFn else { return }
        let trusted = AXIsProcessTrusted()
        if trusted && !fnConnected || !trusted && eventTap != nil {
            register()
        }
    }

    private func installFnTap() {
        if AXIsProcessTrusted() {
            let mask: CGEventMask = (1 << CGEventType.flagsChanged.rawValue)
                | (1 << CGEventType.keyDown.rawValue) | (1 << CGEventType.keyUp.rawValue)
                | (1 << NSEvent.EventType.systemDefined.rawValue)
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
        // Accessibility in System Settings, enable Fn without another restart.
        permissionCheck = Timer.scheduledTimer(withTimeInterval: 3, repeats: true) { [weak self] timer in
            MainActor.assumeIsolated {
                guard let self else { timer.invalidate(); return }
                self.refreshFnConnection()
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
            // Read only whether the Fn gesture became a chord. Ignore Globe's
            // companion key events. No key data leaves this callback.
            if type == .keyDown || type == .keyUp {
                gesture.otherKey(UInt16(truncatingIfNeeded: event.getIntegerValueField(.keyboardEventKeycode)))
            } else if type.rawValue == NSEvent.EventType.systemDefined.rawValue,
                      NSEvent(cgEvent: event)?.subtype.rawValue == 8 {
                // Media keys (NX_SUBTYPE_AUX_CONTROL_BUTTONS) count as chords.
                // Unrelated system notifications must not cancel a plain Fn.
                gesture.otherKey(nil)
            }
        }
    }

    private func dispatch(_ action: FnGesture.Action) {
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
                self?.lastFnTrigger = Date()
                self?.onKeyDown?()
            }
        case .stop:
            DispatchQueue.main.async { [weak self] in self?.onKeyUp?() }
        }
    }

    func unregister() {
        watchingFn = false
        lastFnTrigger = nil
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
        gesture = FnGesture()

        if let key { UnregisterEventHotKey(key) }
        key = nil
        registered = false
        pressed = false
    }

    func stop() {
        unregister()
        if let handler { RemoveEventHandler(handler) }
        handler = nil
    }
}
