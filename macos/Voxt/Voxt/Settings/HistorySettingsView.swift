import SwiftUI
import AppKit

struct HistorySettingsView: View {
    @State private var confirmClear = false

    @ObservedObject var historyStore: TranscriptionHistoryStore
    @State private var copiedEntryID: UUID?

    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            if let error = historyStore.error {
                Text(error).foregroundStyle(.red)
            }
            Text("Click an entry to copy it. Recovered transcripts stay here until you paste them.")
                .font(.callout).foregroundStyle(.secondary)
            GroupBox {
                VStack(alignment: .leading, spacing: 12) {
                    HStack {
                        Text("On This Mac")
                            .font(.headline)
                        Spacer()
                        Button("Clear History", role: .destructive) {
                            confirmClear = true
                        }
                        .controlSize(.small)
                        .disabled(historyStore.entries.isEmpty)
                    }

                    if historyStore.entries.isEmpty {
                        ContentUnavailableView("No Transcripts Yet", systemImage: "waveform",
                                               description: Text("Your transcript will appear here when you finish dictating."))
                    } else {
                        ScrollView {
                            LazyVStack(spacing: 8) {
                                ForEach(historyStore.entries) { entry in
                                    HistoryRow(
                                        entry: entry,
                                        isCopied: copiedEntryID == entry.id,
                                        onCopy: {
                                            guard TextDelivery.copy(entry.text) else { return }
                                            copiedEntryID = entry.id
                                            Task {
                                                try? await Task.sleep(for: .seconds(1.2))
                                                if copiedEntryID == entry.id {
                                                    copiedEntryID = nil
                                                }
                                            }
                                        },
                                        onDelete: {
                                            historyStore.delete(id: entry.id)
                                        }
                                    )
                                    .onAppear {
                                        if entry.id == historyStore.entries.last?.id {
                                            historyStore.loadNextPage()
                                        }
                                    }
                                }

                                if historyStore.hasMore {
                                    Button("Show More") {
                                        historyStore.loadNextPage()
                                    }
                                    .controlSize(.small)
                                    .padding(.top, 4)
                                }
                            }
                        }
                        .frame(maxHeight: .infinity, alignment: .top)
                    }
                }
                .frame(maxWidth: .infinity, alignment: .leading)
                .padding(8)
            }
            .frame(maxHeight: .infinity, alignment: .top)
        }
        .frame(maxHeight: .infinity, alignment: .top)
        .onAppear {
            historyStore.reload()
        }
        .confirmationDialog("Delete all saved transcripts?", isPresented: $confirmClear) {
            Button("Clear History", role: .destructive) { historyStore.clearAll() }
            Button("Cancel", role: .cancel) {}
        } message: {
            Text("This cannot be undone. Audio drafts awaiting recovery will remain.")
        }
    }
}

private struct HistoryRow: View {
    let entry: TranscriptionHistoryEntry
    let isCopied: Bool
    let onCopy: () -> Void
    let onDelete: () -> Void

    @State private var showModelInfo = false

    var body: some View {
        HStack(alignment: .top, spacing: 10) {
            Button(action: onCopy) {
                VStack(alignment: .leading, spacing: 6) {
                    Text(entry.text)
                        .font(.body)
                        .foregroundStyle(.primary)
                        .multilineTextAlignment(.leading)
                        .lineLimit(3)

                    HStack(spacing: 6) {
                        historyBadge
                        Text(metadataText)
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                }
                .frame(maxWidth: .infinity, alignment: .leading)
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)

            if isCopied {
                Text("Copied")
                    .font(.caption)
                    .foregroundStyle(.green)
            }

            Button {
                showModelInfo.toggle()
            } label: {
                Image(systemName: "info.circle")
            }
            .buttonStyle(.plain)
            .help("View Full Transcript")
            .popover(isPresented: $showModelInfo, arrowEdge: .trailing) {
                VStack(alignment: .leading, spacing: 8) {
                    Text("Dictation Details")
                        .font(.headline)
                    detailLine(labelKey: "Local Engine", value: "CPU")
                    if entry.missing > 0 {
                        Text("Segments awaiting recovery · \(entry.missing)").foregroundStyle(.orange)
                    }
                    ScrollView {
                        Text(entry.text).textSelection(.enabled).frame(maxWidth: .infinity, alignment: .leading)
                    }.frame(maxHeight: 260)
                }
                .padding(.vertical, 10)
                .padding(.horizontal, 8)
                .frame(width: 340)
            }

            Button(role: .destructive, action: onDelete) {
                Image(systemName: "trash")
            }
            .buttonStyle(.plain)
            .help("Delete Transcript")
        }
        .padding(10)
        .background(
            RoundedRectangle(cornerRadius: 8, style: .continuous)
                .fill(Color(nsColor: .windowBackgroundColor).opacity(0.75))
        )
        .overlay(
            RoundedRectangle(cornerRadius: 8, style: .continuous)
                .strokeBorder(.quaternary, lineWidth: 1)
        )
    }

    private func detailLine(labelKey: LocalizedStringKey, value: String) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(labelKey)
                .font(.caption)
                .foregroundStyle(.secondary)
            Text(value)
                .font(.subheadline)
        }
    }

    private var metadataText: String {
        let dateText = entry.createdAt.formatted(date: .abbreviated, time: .shortened)
        guard let audioDuration = formattedDuration(entry.audioDurationSeconds) else {
            return dateText
        }
        let format = "%@ · %@"
        return String(format: format, dateText, audioDuration)
    }

    private var historyBadge: some View {
        Group {
            if entry.missing > 0 {
                Text("Pending")
            } else if entry.interrupted {
                Text("Recovered")
            } else {
                Text("Dictation")
            }
        }
        .font(.system(size: 10, weight: .semibold))
        .padding(.horizontal, 6)
        .padding(.vertical, 2)
        .background(
            Capsule(style: .continuous)
                .fill(entry.interrupted ? Color.blue.opacity(0.16) : Color.gray.opacity(0.16))
        )
        .foregroundStyle(entry.interrupted ? Color.blue : Color.secondary)
    }

    private func formattedDuration(_ seconds: TimeInterval?) -> String? {
        guard let seconds else { return nil }
        if seconds < 1 {
            return "\(Int(seconds * 1000)) ms"
        }
        if seconds < 60 {
            return String(format: "%.1f s", seconds)
        }
        let minutes = Int(seconds) / 60
        let remain = Int(seconds) % 60
        return "\(minutes)m \(remain)s"
    }
}
