import Foundation
import Combine

struct TranscriptionHistoryEntry: Identifiable, Codable, Hashable {
    let id: UUID
    let text: String
    let createdAt: Date
    let audioDurationSeconds: TimeInterval
    let interrupted: Bool
    let missing: Int
}

@MainActor
final class TranscriptionHistoryStore: ObservableObject {
    @Published private(set) var entries: [TranscriptionHistoryEntry] = []
    @Published private(set) var error: String?
    private var allEntries: [TranscriptionHistoryEntry] = []
    private var loadedCount = 0
    private let pageSize = 40
    let home: URL
    private var historyURL: URL { home.appendingPathComponent("transcription-history.json") }

    init(home: URL = LocalStorage.home) {
        self.home = home
        reload()
    }

    var hasMore: Bool { loadedCount < allEntries.count }

    func reload() {
        do {
            if FileManager.default.fileExists(atPath: historyURL.path) {
                let data = try Data(contentsOf: historyURL)
                allEntries = try JSONDecoder().decode([TranscriptionHistoryEntry].self, from: data)
                    .sorted { $0.createdAt > $1.createdAt }
            } else {
                allEntries = []
            }
            loadedCount = min(pageSize, allEntries.count)
            entries = Array(allEntries.prefix(loadedCount))
            error = nil
        } catch {
            self.error = "Could not read history. Voxt kept the history file and new audio drafts."
        }
    }

    func loadNextPage() {
        guard hasMore else { return }
        loadedCount = min(loadedCount + pageSize, allEntries.count)
        entries = Array(allEntries.prefix(loadedCount))
    }

    /// A retry replaces the same session, never adds a duplicate. Only clean
    /// up audio after a successful, durable write of the complete transcript.
    func commit(_ result: Transcript, draft: DictationDraft, interrupted: Bool) throws {
        guard result.id == draft.id else { throw DictationError.invalidDraft }
        let existing = allEntries.first { $0.id == result.id }
        if !result.text.isEmpty && (existing?.missing ?? Int.max) > result.missing {
            var proposed = allEntries.filter { $0.id != result.id }
            proposed.append(TranscriptionHistoryEntry(
                id: result.id, text: result.text, createdAt: result.createdAt,
                audioDurationSeconds: result.duration, interrupted: interrupted,
                missing: result.missing
            ))
            try persist(proposed.sorted { $0.createdAt > $1.createdAt })
        }
        if result.missing == 0 { try draft.remove() }
    }

    func delete(id: UUID) {
        try? persist(allEntries.filter { $0.id != id })
    }

    func clearAll() {
        try? persist([])
    }

    private func persist(_ proposed: [TranscriptionHistoryEntry]) throws {
        if error != nil { reload() }
        guard error == nil else { throw DictationError.storage }
        do {
            try LocalStorage.prepare(home)
            try LocalStorage.save(JSONEncoder().encode(proposed), to: historyURL)
            allEntries = proposed
            loadedCount = min(max(loadedCount + 1, pageSize), allEntries.count)
            entries = Array(allEntries.prefix(loadedCount))
        } catch {
            self.error = "Could not save history. Check disk space and retry from the menu bar."
            throw error
        }
    }
}
