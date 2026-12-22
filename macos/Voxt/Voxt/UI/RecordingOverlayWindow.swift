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
        let content = OverlayContent(state: state)
        let hosting = NSHostingView(rootView: content)
        hosting.translatesAutoresizingMaskIntoConstraints = false
        contentView = hosting
        hostingView = hosting

        // Position at top-center or bottom-center based on settings.
        let size = CGSize(width: 360, height: 140)
        let fixedEdgeDistance: CGFloat = 30
        if let screen = NSScreen.main {
            let x = screen.visibleFrame.midX - size.width / 2
            let y: CGFloat
            switch position {
            case .bottom:
                y = screen.visibleFrame.minY + fixedEdgeDistance
            case .top:
                y = screen.visibleFrame.maxY - size.height - fixedEdgeDistance
            }
            setFrame(CGRect(origin: CGPoint(x: x, y: y), size: size), display: false)
        }

        alphaValue = 1
        orderFrontRegardless()
    }

    func hide() {
        orderOut(nil)
        contentView = nil
        hostingView = nil
    }
}

// MARK: - SwiftUI content hosted inside the panel

private struct OverlayContent: View {
    @ObservedObject var state: OverlayState

    var body: some View {
        WaveformView(
            audioLevel: state.audioLevel,
            isRecording: state.isRecording,
            transcribedText: state.transcribedText,
            isProcessing: state.isProcessing,
            isCompleting: state.isCompleting,
            seconds: state.seconds,
            message: state.message
        )
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .center)
        .padding(.top, 8)
    }
}
