import AppKit
import SwiftUI
import Combine

/// Observable state that drives the overlay UI.
@MainActor
class OverlayState: ObservableObject {
    @Published var isRecording = false
    @Published var audioLevel: Float = 0.0
    @Published var transcribedText = ""
    @Published var isProcessing = false
    @Published var isCompleting = false

    @Published var seconds = 0
    @Published var message = ""

    func reset() {
        isRecording = false
        audioLevel = 0
        transcribedText = ""
        isProcessing = false
        isCompleting = false
        seconds = 0
        message = ""
    }

    /// The text for the preview. A long transcript loses its start in steps,
    /// so the lines in view do not wrap again with every new word.
    static func tail(_ text: String, keep: Int = 1_500, step: Int = 500) -> String {
        let count = text.count
        guard count > keep + step else { return text }
        return String(text.dropFirst((count - keep) / step * step))
    }
}

/// A borderless, non-activating floating panel that sits at the bottom-center
/// of the main screen and hosts the WaveformView.
class RecordingOverlayWindow: NSPanel {

    private var hostingView: NSHostingView<OverlayContent>?

    init() {
        super.init(
            contentRect: .zero,
            styleMask: [.borderless, .nonactivatingPanel],
            backing: .buffered,
            defer: false
        )

        level = .floating
        isOpaque = false
        backgroundColor = .clear
        hasShadow = false
        isMovableByWindowBackground = false
        collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary]
        ignoresMouseEvents = true
    }

    func show(state: OverlayState, position: OverlayPosition) {
        place(state: state, position: position)
        alphaValue = 1
        orderFrontRegardless()
    }

    /// Sets the content and the frame without showing the panel.
    func place(state: OverlayState, position: OverlayPosition) {
        let content = OverlayContent(state: state, position: position)
        let hosting = NSHostingView(rootView: content)
        hosting.translatesAutoresizingMaskIntoConstraints = false
        contentView = hosting
        hostingView = hosting

        // The panel is transparent and has room for the full preview. The
        // bubble stays near the chosen screen edge and grows away from it.
        if let screen = NSScreen.main {
            let size = Self.size
            let x = screen.visibleFrame.midX - size.width / 2
            let y: CGFloat
            switch position {
            case .bottom:
                y = screen.visibleFrame.minY + Self.edgeDistance
            case .top:
                y = screen.visibleFrame.maxY - size.height - Self.edgeDistance
            }
            setFrame(CGRect(origin: CGPoint(x: x, y: y), size: size), display: false)
        }
    }

    static let size = CGSize(width: 680, height: 400)
    static let edgeDistance: CGFloat = 30
    /// Distance from the panel edge to the bubble.
    static let bubbleInset: CGFloat = 44

    func hide() {
        orderOut(nil)
        contentView = nil
        hostingView = nil
    }
}

// MARK: - SwiftUI content hosted inside the panel

private struct OverlayContent: View {
    @ObservedObject var state: OverlayState
    let position: OverlayPosition

    var body: some View {
        WaveformView(
            audioLevel: state.audioLevel,
            isRecording: state.isRecording,
            transcribedText: state.transcribedText,
            isProcessing: state.isProcessing,
            isCompleting: state.isCompleting,
            seconds: state.seconds,
            message: state.message,
            edge: position == .top ? .top : .bottom
        )
        .padding(position == .top ? .top : .bottom, RecordingOverlayWindow.bubbleInset)
    }
}
