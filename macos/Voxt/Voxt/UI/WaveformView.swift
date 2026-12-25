import SwiftUI

struct WaveformView: View {
    var audioLevel: Float
    var isRecording: Bool
    var transcribedText: String
    var isProcessing: Bool = false
    var isCompleting: Bool = false
    var seconds: Int = 0
    var message: String = ""
    /// The screen edge that the bubble stays at while it grows with the text.
    var edge: VerticalEdge? = nil
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    /// The text preview. Its height follows the text up to about twelve
    /// lines of Chinese. After that the oldest lines leave at the top.
    static let previewWidth: CGFloat = 520
    static let previewHeight: CGFloat = 252

    private var duration: String {
        if seconds >= 3_600 {
            return String(format: "%d:%02d:%02d", seconds / 3_600, (seconds / 60) % 60, seconds % 60)
        }
        return String(format: "%02d:%02d", seconds / 60, seconds % 60)
    }

    // Number of bars in the waveform
    private let barCount = 16
    @State private var phases: [Double] = (0..<16).map { Double($0) * 0.4 }
    @State private var animTimer: Timer?
    @State private var appeared = false
    @State private var textHeight: CGFloat = 0
    @State private var spinAngle: Double = 0

    /// Whether we have text to show (drives expansion)
    private var hasText: Bool { !transcribedText.isEmpty }

    /// Keep expanded layout while text exists to avoid UI jumps during recognition.
    private var isCompact: Bool { !hasText }

    private var cornerRadius: CGFloat { isCompact ? 24 : 20 }
    private var textOverflows: Bool { textHeight > Self.previewHeight + 0.5 }
    private var alignment: Alignment { edge == .top ? .top : edge == .bottom ? .bottom : .center }
    private var scaleAnchor: UnitPoint { edge == .bottom ? .bottom : .top }

    var body: some View {
        VStack(spacing: isCompact ? 0 : 8) {
            HStack(spacing: 10) {
                // Icon: spinner when processing, voxt icon otherwise
                if isCompleting {
                    Image(systemName: "checkmark.circle.fill")
                        .font(.system(size: 15, weight: .semibold))
                        .foregroundStyle(.white.opacity(0.95))
                        .transition(.opacity)
                } else if isProcessing {
                    processingSpinner
                } else {
                    Image("voxt")
                        .resizable()
                        .renderingMode(.template)
                        .aspectRatio(contentMode: .fit)
                        .frame(width: 16, height: 16)
                        .foregroundStyle(.white)
                        .opacity(0.9)
                        .transition(.opacity)
                }

                if !message.isEmpty {
                    Text(message)
                        .font(.system(size: 13, weight: .medium))
                        .foregroundStyle(.white)
                        .lineLimit(2)
                        .fixedSize(horizontal: false, vertical: true)
                } else if isProcessing {
                    processingBars
                        .transition(.opacity)
                } else {
                    waveformBars
                        .transition(.opacity)
                    Text(duration)
                        .font(.system(size: 12, weight: .medium, design: .rounded))
                        .monospacedDigit()
                        .foregroundStyle(.white.opacity(0.92))
                }
            }
            .animation(.easeInOut(duration: 0.25), value: isProcessing)

            // Keep text visible during recognition to avoid layout flicker.
            if hasText {
                NewestLines(width: Self.previewWidth, limit: Self.previewHeight) {
                    Text(transcribedText)
                        .font(.system(size: 13, weight: .medium))
                        .lineSpacing(3)
                        .foregroundStyle(.white.opacity(0.9))
                        .multilineTextAlignment(.leading)
                        .fixedSize(horizontal: false, vertical: true)
                        .onGeometryChange(for: CGFloat.self) { $0.size.height } action: { textHeight = $0 }
                }
                .clipped()
                .mask(
                    VStack(spacing: 0) {
                        if textOverflows {
                            LinearGradient(colors: [.clear, .white], startPoint: .top, endPoint: .bottom)
                                .frame(height: 22)
                        }
                        Color.white
                    }
                )
                .transition(.opacity)
            }
        }
        .padding(.horizontal, isCompact ? 14 : 20)
        .padding(.vertical, isCompact ? 10 : 12)
        .background(
            RoundedRectangle(cornerRadius: cornerRadius, style: .continuous)
                .fill(.black.opacity(0.82))
                .overlay(
                    RoundedRectangle(cornerRadius: cornerRadius, style: .continuous)
                        .strokeBorder(.white.opacity(0.12), lineWidth: 1)
                )
        )
        .animation(.spring(response: 0.4, dampingFraction: 0.55, blendDuration: 0.1), value: isCompact)
        .animation(.spring(response: 0.4, dampingFraction: 0.55, blendDuration: 0.1), value: hasText)
        .scaleEffect(appeared || reduceMotion ? 1.0 : 0.5, anchor: scaleAnchor)
        .opacity(appeared ? 1.0 : 0.0)
        .animation(.spring(response: 0.35, dampingFraction: 0.5, blendDuration: 0.1), value: appeared)
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: alignment)
        .onAppear {
            if !reduceMotion { startAnimating() }
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.02) {
                appeared = true
            }
        }
        .onDisappear {
            stopAnimating()
            appeared = false
        }
    }

    // MARK: - Waveform bars (recording state)

    private var waveformBars: some View {
        HStack(alignment: .center, spacing: 2.5) {
            ForEach(0..<barCount, id: \.self) { index in
                RoundedRectangle(cornerRadius: 1.5)
                    .fill(.white)
                    .frame(width: 2.5, height: barHeight(for: index))
                    .animation(.easeInOut(duration: 0.1), value: audioLevel)
            }
        }
        .frame(height: 24)
    }

    // MARK: - Processing bars (processing state)

    private var processingBars: some View {
        HStack(alignment: .center, spacing: 2.5) {
            ForEach(0..<barCount, id: \.self) { index in
                RoundedRectangle(cornerRadius: 1.5)
                    .fill(.white.opacity(processingBarOpacity(for: index)))
                    .frame(width: 2.5, height: processingBarHeight(for: index))
            }
        }
        .frame(height: 24)
    }

    // MARK: - Processing spinner

    private var processingSpinner: some View {
        Circle()
            .trim(from: 0, to: 0.7)
            .stroke(.white.opacity(0.9), style: StrokeStyle(lineWidth: 1.5, lineCap: .round))
            .frame(width: 14, height: 14)
            .rotationEffect(.degrees(spinAngle))
            .onAppear {
                withAnimation(.linear(duration: 0.8).repeatForever(autoreverses: false)) {
                    spinAngle = 360
                }
            }
    }

    // MARK: - Bar helpers

    private func barHeight(for index: Int) -> CGFloat {
        let level = CGFloat(audioLevel)
        let phase = phases[index]
        let sine = (sin(phase) + 1) / 2
        let minH: CGFloat = 3
        let maxH: CGFloat = 22

        if isRecording {
            let driven = minH + (maxH - minH) * level * CGFloat(sine * 0.7 + 0.3)
            return max(minH, driven)
        } else {
            return minH + (maxH * 0.15) * CGFloat(sine)
        }
    }

    /// Gentle wave pattern for processing bars — subtle, low variance
    private func processingBarHeight(for index: Int) -> CGFloat {
        let phase = phases[index]
        let sine = (sin(phase) + 1) / 2
        let minH: CGFloat = 6
        let maxH: CGFloat = 10
        return minH + (maxH - minH) * CGFloat(sine)
    }

    /// Shimmer opacity for processing bars
    private func processingBarOpacity(for index: Int) -> Double {
        let phase = phases[index]
        let sine = (sin(phase * 1.2) + 1) / 2
        return 0.35 + 0.4 * sine
    }

    // MARK: - Animation timer

    private func startAnimating() {
        animTimer = Timer.scheduledTimer(withTimeInterval: 1.0 / 30.0, repeats: true) { _ in
            Task { @MainActor in
                let speed: Double = isRecording ? 0.18 : (isProcessing ? 0.08 : 0.05)
                for i in 0..<barCount {
                    phases[i] += speed + Double(i) * 0.008
                }
            }
        }
    }

    private func stopAnimating() {
        animTimer?.invalidate()
        animTimer = nil
    }
}

/// Short text keeps its own width. Text that needs more than one line takes
/// the full width, and its height follows the text up to a limit. Taller
/// text keeps its last lines in view and extends past the top edge.
private struct NewestLines: Layout {
    var width: CGFloat
    var limit: CGFloat

    func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
        guard let content = subviews.first else { return .zero }
        let unwrapped = content.sizeThatFits(.unspecified)
        if unwrapped.width <= width {
            return CGSize(width: unwrapped.width, height: min(unwrapped.height, limit))
        }
        let wrapped = content.sizeThatFits(ProposedViewSize(width: width, height: nil))
        return CGSize(width: width, height: min(wrapped.height, limit))
    }

    func placeSubviews(in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) {
        subviews.first?.place(at: CGPoint(x: bounds.minX, y: bounds.maxY), anchor: .bottomLeading,
                              proposal: ProposedViewSize(width: bounds.width, height: nil))
    }
}
