import Foundation
import OSLog

enum Hotwords {
    static let limit = 1024

    static func parse(_ raw: String) -> [String] {
        summary(raw).words
    }

    /// Count Unicode scalars and one separator between terms, just like the
    /// second-pass prompt. Keep whole terms in the order the user entered them.
    static func summary(_ raw: String) -> (words: [String], used: Int, truncated: Bool) {
        var words: [String] = []
        var seen = Set<String>()
        var used = 0
        for part in raw.split(whereSeparator: { $0.isNewline || ",\u{FF0C}\u{3001};\u{FF1B}".contains($0) }) {
            let word = part.trimmingCharacters(in: .whitespaces)
            guard !word.isEmpty, !word.contains("<"), !word.contains(">"), seen.insert(word).inserted else { continue }
            let next = used + word.unicodeScalars.count + (words.isEmpty ? 0 : 1)
            guard next <= limit else { return (words, used, true) }
            used = next
            words.append(word)
        }
        return (words, used, false)
    }
}

enum SecondPass {
    static let log = Logger(subsystem: "com.nomoat.VoxtLocal", category: "second-pass")

    static var modelDirectory: URL {
        #if VOXT_LOCAL_TESTS
        if let local = ProcessInfo.processInfo.environment["VOXT_TEST_MODELS"], !local.isEmpty {
            return URL(fileURLWithPath: local, isDirectory: true)
        }
        #endif
        return LocalStorage.home.appendingPathComponent("Models", isDirectory: true)
    }

    static var weights: URL {
        modelDirectory.appendingPathComponent("metal", isDirectory: true)
    }

    static func installed(at folder: URL = weights) -> Bool {
        // The bundled MLX library needs this system.
        guard #available(macOS 26.2, *) else { return false }
        let files = FileManager.default
        guard files.fileExists(atPath: folder.appendingPathComponent("tokenizer.json").path),
              files.fileExists(atPath: folder.appendingPathComponent("prompt.json").path) else { return false }
        return (0..<16).allSatisfy {
            FileManager.default.fileExists(atPath: folder.appendingPathComponent("1_0_0_0_\($0).metal.weight").path)
        }
    }
}
