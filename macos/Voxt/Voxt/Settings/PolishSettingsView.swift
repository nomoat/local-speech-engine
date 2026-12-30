import SwiftUI

struct PolishSettingsView: View {
    @AppStorage(AppPreferenceKey.secondPass) private var enabled = true
    @AppStorage(AppPreferenceKey.hotwords) private var hotwords = ""
    @AppStorage(AppPreferenceKey.speechModel) private var speechModel = SpeechModel.selected.rawValue
    @State private var installed = SecondPass.installed()

    var body: some View {
        let vocabulary = Hotwords.summary(hotwords)
        // TinyASR reviews its own sentences and takes the vocabulary directly.
        let standard = speechModel == SpeechModel.standard.rawValue
        VStack(alignment: .leading, spacing: 16) {
            GroupBox {
                VStack(alignment: .leading, spacing: 12) {
                    Text("Sentence Review").font(.headline)
                    Toggle("Run a Second Pass After Each Sentence", isOn: $enabled)
                        .disabled(!installed || !standard)
                    if !standard {
                        Text("TinyASR reviews each sentence itself. This switch applies to the Doubao model only.")
                            .font(.caption).foregroundStyle(.orange)
                    }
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
                        .disabled(standard && (!installed || !enabled))
                    HStack {
                        Text("Enter names, places, or terms separated by commas or line breaks.")
                        Spacer()
                        Text("\(vocabulary.used) / \(Hotwords.limit) characters")
                            .foregroundStyle(vocabulary.truncated ? .orange : .secondary)
                    }
                    .font(.caption).foregroundStyle(.secondary)
                    Text(vocabulary.truncated
                         ? "Voxt stops at the first term that would exceed \(Hotwords.limit) characters."
                         : "Voxt uses these spellings as hints when the sound matches. It may choose another spelling.")
                        .font(.caption).foregroundStyle(vocabulary.truncated ? .orange : .secondary)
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
