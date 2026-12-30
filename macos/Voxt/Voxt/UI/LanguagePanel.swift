import AppKit
import SwiftUI

/// The language button of a dictation. A small panel of its own, because the
/// overlay lets every click through. It takes neither focus nor activation.
final class LanguagePanel: NSPanel {
    private static let size = CGSize(width: 96, height: 28)

    init() {
        super.init(contentRect: .zero, styleMask: [.borderless, .nonactivatingPanel],
                   backing: .buffered, defer: false)
        level = .floating
        isOpaque = false
        backgroundColor = .clear
        hasShadow = false
        hidesOnDeactivate = false
        collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary]
    }

    /// Between the overlay's bubble and the screen edge.
    func show(english: Bool, position: OverlayPosition, choose: @escaping (Bool) -> Void) {
        contentView = FirstClickView(rootView: LanguageButton(english: english, choose: choose))
        if let area = NSScreen.main?.visibleFrame {
            let gap = RecordingOverlayWindow.edgeDistance + (RecordingOverlayWindow.bubbleInset - Self.size.height) / 2
            let y = position == .top ? area.maxY - gap - Self.size.height : area.minY + gap
            setFrame(CGRect(origin: CGPoint(x: area.midX - Self.size.width / 2, y: y), size: Self.size), display: true)
        }
        orderFrontRegardless()
    }

    func hide() {
        orderOut(nil)
        contentView = nil
    }
}

/// The panel is never the key window, so its first click must count.
private final class FirstClickView: NSHostingView<LanguageButton> {
    override func acceptsFirstMouse(for event: NSEvent?) -> Bool { true }
}

private struct LanguageButton: View {
    let english: Bool
    let choose: (Bool) -> Void

    var body: some View {
        HStack(spacing: 0) {
            side("中", label: "Chinese", value: false)
            side("EN", label: "English", value: true)
        }
        .padding(2)
        .background(Capsule().fill(.black.opacity(0.82)))
        .overlay(Capsule().strokeBorder(.white.opacity(0.16)))
    }

    private func side(_ title: String, label: String, value: Bool) -> some View {
        let active = english == value
        return Button { if !active { choose(value) } } label: {
            Text(title)
                .font(.system(size: 12, weight: .semibold))
                .foregroundStyle(active ? Color.black : .white.opacity(0.8))
                .frame(maxWidth: .infinity, maxHeight: .infinity)
                .background(Capsule().fill(active ? Color.white.opacity(0.92) : .clear))
                .contentShape(Capsule())
        }
        .buttonStyle(.plain)
        .accessibilityLabel(label)
        .accessibilityAddTraits(active ? .isSelected : [])
    }
}
