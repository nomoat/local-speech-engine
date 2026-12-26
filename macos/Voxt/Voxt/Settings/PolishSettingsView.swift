import SwiftUI

struct PolishSettingsView: View {
    @AppStorage(AppPreferenceKey.secondPass) private var enabled = true
    @AppStorage(AppPreferenceKey.hotwords) private var hotwords = ""
    @State private var installed = SecondPass.installed()

    private var words: [String] { Hotwords.parse(hotwords) }
    private var used: Int { words.joined(separator: "\u{3001}").unicodeScalars.count }
    private var dropped: Bool {
        hotwords.split(whereSeparator: { $0.isNewline || ",\u{FF0C}\u{3001};\u{FF1B}".contains($0) })
            .filter { !$0.trimmingCharacters(in: .whitespaces).isEmpty }.count > words.count
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            GroupBox {
                VStack(alignment: .leading, spacing: 12) {
                    Text("Sentence Review").font(.headline)
                    Toggle("Run a Second Pass After Each Sentence", isOn: $enabled)
                        .disabled(!installed)
                    Text("After a two-second pause or when you stop, Voxt transcribes the last sentence again on this Mac. It adds punctuation, formats numbers, and corrects similar-sounding words. This usually takes less than a second.")
                        .font(.caption).foregroundStyle(.secondary)
                    HStack {
                        Text("Second Pass").foregroundStyle(.secondary)
                        Spacer()
                        if installed {
                            Label("Installed", systemImage: "checkmark.circle")
                        } else {
                            Text("Missing. Live text only.").foregroundStyle(.orange)
                        }
                    }
                    if !installed {
                        Text("Run the Voxt Local installer again to download the second-pass model (about 1.1 GB).")
                            .font(.caption).foregroundStyle(.secondary)
                    }
                }
                .frame(maxWidth: .infinity, alignment: .leading)
                .padding(8)
            }
            GroupBox {
                VStack(alignment: .leading, spacing: 12) {
                    Text("Vocabulary").font(.headline)
                    TextEditor(text: $hotwords)
                        .font(.body)
                        .frame(height: 150)
                        .scrollContentBackground(.hidden)
                        .padding(6)
                        .background(RoundedRectangle(cornerRadius: 6).fill(Color(nsColor: .textBackgroundColor)))
                        .overlay(RoundedRectangle(cornerRadius: 6).strokeBorder(Color.primary.opacity(0.12)))
                        .disabled(!installed || !enabled)
                    HStack {
                        Text("Enter names, places, or terms separated by commas or line breaks.")
                        Spacer()
                        Text("\(used) / \(Hotwords.limit) characters")
                            .foregroundStyle(dropped ? .orange : .secondary)
                    }
                    .font(.caption).foregroundStyle(.secondary)
                    Text(dropped ? "Voxt skips terms beyond the \(Hotwords.limit)-character limit."
                                 : "Voxt uses these spellings as hints when the sound matches. It may choose another spelling.")
                        .font(.caption).foregroundStyle(dropped ? .orange : .secondary)
                }
                .frame(maxWidth: .infinity, alignment: .leading)
                .padding(8)
            }
        }
        .onAppear { installed = SecondPass.installed() }
        .onReceive(NotificationCenter.default.publisher(for: NSApplication.didBecomeActiveNotification)) { _ in
            installed = SecondPass.installed()
        }
    }
}
