import Foundation

enum LocalStorage {
    static var home: URL {
        FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("Voxt Local", isDirectory: true)
    }

    static func prepare(_ directory: URL) throws {
        let manager = FileManager.default
        try manager.createDirectory(at: directory, withIntermediateDirectories: true,
                                    attributes: [.posixPermissions: 0o700])
        let info = try directory.resourceValues(forKeys: [.isDirectoryKey, .isSymbolicLinkKey])
        guard info.isDirectory == true, info.isSymbolicLink != true else { throw DictationError.storage }
        try manager.setAttributes([.posixPermissions: 0o700], ofItemAtPath: directory.path)
        var values = URLResourceValues()
        values.isExcludedFromBackup = true
        var url = directory
        try url.setResourceValues(values)
    }

    /// An atomic replacement keeps the last good version on write failure.
    static func save(_ data: Data, to url: URL) throws {
        try data.write(to: url, options: .atomic)
        try FileManager.default.setAttributes([.posixPermissions: 0o600], ofItemAtPath: url.path)
        let handle = try FileHandle(forWritingTo: url)
        defer { try? handle.close() }
        try handle.synchronize()
    }
}

struct Transcript {
    /// Two pieces of one dictation, in order. English words and sentences
    /// get a space between them. Chinese text needs none.
    static func join(_ left: String, _ right: String) -> String {
        if let last = left.last, let first = right.first, last.isASCII, first.isASCII,
           last.isLetter || last.isNumber || ".,!?;:".contains(last), first.isLetter || first.isNumber {
            return left + " " + right
        }
        return left + right
    }

    let id: UUID
    let createdAt: Date
    let text: String
    let duration: TimeInterval
    let missing: Int
}

/// One directory per session, including the unsealed tail of a live recording.
/// Online inference receives PCM directly. Only recovery reads audio files.
struct DictationDraft {
    let id: UUID
    let directory: URL
    let createdAt: Date
    private static let manager = FileManager.default

    private static func root(in home: URL) -> URL {
        home.appendingPathComponent("Drafts", isDirectory: true)
    }

    static func start(in home: URL = LocalStorage.home) throws -> Self {
        try LocalStorage.prepare(home)
        let root = root(in: home)
        try LocalStorage.prepare(root)
        let id = UUID()
        let directory = root.appendingPathComponent(id.uuidString, isDirectory: true)
        try LocalStorage.prepare(directory)
        return Self(id: id, directory: directory, createdAt: Date())
    }

    static func pending(in home: URL = LocalStorage.home) throws -> [Self] {
        let root = root(in: home)
        guard manager.fileExists(atPath: root.path) else { return [] }
        let keys: Set<URLResourceKey> = [.isDirectoryKey, .isSymbolicLinkKey, .creationDateKey]
        let urls = try manager.contentsOfDirectory(at: root, includingPropertiesForKeys: Array(keys))
        return try urls.compactMap { url -> Self? in
            guard let id = UUID(uuidString: url.lastPathComponent) else { return nil }
            let info = try url.resourceValues(forKeys: keys)
            guard info.isDirectory == true, info.isSymbolicLink != true else { return nil }
            return Self(id: id, directory: url, createdAt: info.creationDate ?? Date())
        }.sorted { $0.createdAt < $1.createdAt }
    }

    func file(_ index: Int) -> URL {
        directory.appendingPathComponent(String(format: "%09d.pcm", index))
    }

    private func chunks() throws -> [URL] {
        let files = try Self.manager.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil)
        return try files.filter { file in
            guard file.pathExtension == "pcm" else { return false }
            let info = try file.resourceValues(forKeys: [.isRegularFileKey, .isSymbolicLinkKey])
            guard info.isRegularFile == true, info.isSymbolicLink != true,
                  let index = Int(file.deletingPathExtension().lastPathComponent),
                  file.lastPathComponent == self.file(index).lastPathComponent else {
                throw DictationError.invalidDraft
            }
            return true
        }.sorted { $0.lastPathComponent < $1.lastPathComponent }
    }

    func save(_ text: String, for pcm: URL) throws {
        try LocalStorage.save(Data(text.utf8), to: pcm.deletingPathExtension().appendingPathExtension("txt"))
    }

    @discardableResult
    func process(_ pcm: URL, with engine: SegmentRecognizing) throws -> String {
        let txt = pcm.deletingPathExtension().appendingPathExtension("txt")
        if let existing = try? String(contentsOf: txt, encoding: .utf8) { return existing }
        let count = try byteCount(pcm)
        let result: String
        if count < 2 {
            result = ""
        } else {
            // A hard stop may leave a final sub-100 ms fragment or partial sample.
            // Pad a private copy instead of modifying the original evidence.
            var input = pcm
            let padded = directory.appendingPathComponent(".tail")
            defer { if input == padded { try? Self.manager.removeItem(at: padded) } }
            if count < 3_200 || count % 2 != 0 {
                var bytes = try Data(contentsOf: pcm)
                if !bytes.count.isMultiple(of: 2) { bytes.removeLast() }
                if bytes.count < 3_200 { bytes.append(Data(count: 3_200 - bytes.count)) }
                try LocalStorage.save(bytes, to: padded)
                input = padded
            }
            result = try engine.recognize(input)
        }
        try save(result, for: pcm)
        return result
    }

    private func byteCount(_ file: URL) throws -> Int {
        guard let size = try file.resourceValues(forKeys: [.fileSizeKey]).fileSize,
              size <= 1_920_000 else { throw DictationError.invalidDraft }
        return size
    }

    /// Retry missing segments only. Stable IDs also cover crashes between
    /// committing history and removing this directory.
    func collect(retrying engine: SegmentRecognizing? = nil) throws -> Transcript {
        var text = ""
        var bytes = 0
        var missing = 0
        for pcm in try chunks() {
            bytes += try byteCount(pcm)
            do {
                let next: String
                if let engine {
                    next = try process(pcm, with: engine)
                } else {
                    next = try String(contentsOf: pcm.deletingPathExtension().appendingPathExtension("txt"),
                                      encoding: .utf8)
                }
                text = Transcript.join(text, next)
            } catch {
                missing += 1
            }
        }
        return Transcript(id: id, createdAt: createdAt, text: text,
                          duration: Double(bytes / 2) / 16_000, missing: missing)
    }

    func remove() throws {
        guard UUID(uuidString: directory.lastPathComponent) == id else { throw DictationError.invalidDraft }
        try Self.manager.removeItem(at: directory)
    }
}
