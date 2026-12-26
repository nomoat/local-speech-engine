import Foundation
import OSLog

enum Hotwords {
    static let limit = 200

    /// Names and terms as the settings field holds them, one per line or
    /// separated by commas. The model takes at most 200 characters in all.
    static func parse(_ raw: String) -> [String] {
        var words: [String] = []
        var used = 0
        for part in raw.split(whereSeparator: { $0.isNewline || ",\u{FF0C}\u{3001};\u{FF1B}".contains($0) }) {
            let word = part.trimmingCharacters(in: .whitespaces)
            guard !word.isEmpty, !word.contains("<"), !word.contains(">"), !words.contains(word) else { continue }
            let next = used + word.unicodeScalars.count + (words.isEmpty ? 0 : 1)
            guard next <= limit else { break }
            used = next
            words.append(word)
        }
        return words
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
        let files = FileManager.default
        guard files.fileExists(atPath: folder.appendingPathComponent("tokenizer.json").path),
              files.fileExists(atPath: folder.appendingPathComponent("prompt.json").path) else { return false }
        return (0..<16).allSatisfy {
            FileManager.default.fileExists(atPath: folder.appendingPathComponent("1_0_0_0_\($0).metal.weight").path)
        }
    }
}
