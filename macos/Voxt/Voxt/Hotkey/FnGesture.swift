import AppKit
import Carbon

/// Fn is a modifier. Commit a tap on release so Fn+Delete, Fn+arrows,
/// the function row and other chords can keep their normal behavior.
struct FnGesture {
    enum Action: Equatable { case none, armHold, toggle, start, stop }
    private(set) var down = false
    private var eligible = false
    private var holding = false
    private var mode: HotkeyPreference.TriggerMode = .tap
    private static let others: CGEventFlags = [.maskCommand, .maskAlternate, .maskControl, .maskShift]
    private static let globe: UInt16 = 179 // Supplemental event on Apple Globe keyboards.

    mutating func flagsChanged(key: UInt16, flags: CGEventFlags,
                               trigger: HotkeyPreference.TriggerMode) -> Action {
        if key == Self.globe { return .none }
        guard key == UInt16(kVK_Function) else {
            if down { eligible = false }
            return .none
        }
        let plain = flags.intersection(Self.others).isEmpty
        if flags.contains(.maskSecondaryFn) {
            guard !down else { return .none }
            down = true
            eligible = plain
            mode = trigger
            return eligible && mode == .longPress ? .armHold : .none
        }
        guard down else { return .none }
        defer { self = Self() }
        if holding { return .stop }
        return plain && eligible && mode == .tap ? .toggle : .none
    }

    mutating func otherKey(_ code: UInt16?) {
        guard down, code != Self.globe, code != UInt16(kVK_Function) else { return }
        eligible = false
    }

    mutating func holdElapsed() -> Action {
        guard down, eligible, !holding, mode == .longPress else { return .none }
        holding = true
        return .start
    }

    mutating func cancel() -> Action {
        defer { self = Self() }
        return holding ? .stop : .none
    }
}
