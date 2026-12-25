import AppKit
import Carbon

/// A modifier pressed alone. Commit a tap on release so Fn+Delete, ⌘C,
/// ⌘-click, the function row and other chords can keep their normal behavior.
struct SoloKeyGesture {
    enum Action: Equatable { case none, armHold, toggle, start, stop }
    let key: HotkeyPreference.SoloKey
    private(set) var down = false
    private var eligible = false
    private var holding = false
    private var mode: HotkeyPreference.TriggerMode = .tap
    private static let globe: UInt16 = 179 // Supplemental event on Apple Globe keyboards.

    init(_ key: HotkeyPreference.SoloKey = .fn) { self.key = key }

    mutating func flagsChanged(key code: UInt16, flags: CGEventFlags,
                               trigger: HotkeyPreference.TriggerMode) -> Action {
        if code == Self.globe { return .none }
        guard code == key.keyCode else {
            if down { eligible = false }
            return .none
        }
        let plain = flags.intersection(key.others).isEmpty
        if flags.contains(key.held) {
            guard !down else { return .none }
            down = true
            eligible = plain
            mode = trigger
            return eligible && mode == .longPress ? .armHold : .none
        }
        guard down else { return .none }
        defer { self = Self(key) }
        if holding { return .stop }
        return plain && eligible && mode == .tap ? .toggle : .none
    }

    /// Another key or a mouse button went down while the modifier was held.
    mutating func otherKey(_ code: UInt16?) {
        guard down, code != Self.globe, code != key.keyCode else { return }
        eligible = false
    }

    mutating func holdElapsed() -> Action {
        guard down, eligible, !holding, mode == .longPress else { return .none }
        holding = true
        return .start
    }

    mutating func cancel() -> Action {
        defer { self = Self(key) }
        return holding ? .stop : .none
    }
}
