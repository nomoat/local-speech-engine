import Foundation

enum DictationError: Error {
    case missingEngine, unsupportedAudio, recognitionFailed, invalidDraft, storage, inputDevice
}

protocol SegmentRecognizing {
    /// The text of one saved piece of a recording.
    func recognize(_ pcm: URL) throws -> String
    /// The recognizer of one dictation. `text` receives the whole text so far,
    /// on any thread.
    func openStream(text: @escaping (String) -> Void) throws -> LiveRecognizing?
}

extension SegmentRecognizing {
    func openStream(text: @escaping (String) -> Void) throws -> LiveRecognizing? { nil }
}

/// The standard recognizer: asr-live. The streaming model reads all the audio
/// and writes the text. The voice detector finds where an utterance begins
/// and ends, and each utterance gets its final text from the second pass.
/// Speech that the detector does not hear still becomes text. A separate
/// process isolates failures from the recorder.
struct LocalEngine: SegmentRecognizing {
    /// How long an utterance waits for the second pass.
    static let polishWait: TimeInterval = 6

    let executable: URL
    /// The folder of the second-pass weights. Nil: keep the streaming text.
    var weights: URL?
    var hotwords: [String] = []

    init(bundle: Bundle = .main) {
        executable = bundle.bundleURL.appendingPathComponent("Contents/Helpers/asr-live")
    }

    init(executable: URL) { self.executable = executable }

    /// The streaming model is a separate download.
    static func installed(in folder: URL = SecondPass.modelDirectory) -> Bool {
        let cpu = folder.appendingPathComponent("cpu", isDirectory: true)
        return (0..<5).allSatisfy {
            FileManager.default.fileExists(atPath: cpu.appendingPathComponent("0_0_0_0_\($0).static").path)
        }
    }

    func openStream(text: @escaping (String) -> Void) throws -> LiveRecognizing? {
        var arguments = ["--second-pass-timeout", String(Int(Self.polishWait))]
        if let weights {
            arguments += ["--second-pass-weights", weights.path]
            for word in hotwords { arguments += ["--hotword", word] }
        } else {
            arguments.append("--no-second-pass")
        }
        return try LocalSpeechStream(executable: executable, arguments: arguments, text: text)
    }

    /// Saved audio after a failure or a crash. The streaming text only.
    func recognize(_ pcm: URL) throws -> String {
        try SavedAudio.recognize(pcm, with: executable, arguments: ["--text", "--no-second-pass"])
    }
}

enum SavedAudio {
    /// Run a recognizer over one saved file. It prints one line for each utterance.
    static func recognize(_ pcm: URL, with executable: URL, arguments: [String],
                          models: URL = SecondPass.modelDirectory) throws -> String {
        guard FileManager.default.isExecutableFile(atPath: executable.path) else {
            throw DictationError.missingEngine
        }
        let process = Process()
        process.executableURL = executable
        process.arguments = arguments + [pcm.path]
        process.environment = ["ASR_MODEL": models.path]
        let output = Pipe()
        process.standardOutput = output
        process.standardInput = FileHandle.nullDevice
        process.standardError = FileHandle.nullDevice

        try process.run()
        let timeout = DispatchWorkItem {
            if process.isRunning { kill(process.processIdentifier, SIGKILL) }
        }
        DispatchQueue.global().asyncAfter(deadline: .now() + 60, execute: timeout)
        defer { timeout.cancel() }
        let bytes = output.fileHandleForReading.readDataToEndOfFile()
        process.waitUntilExit()
        guard process.terminationReason == .exit, process.terminationStatus == 0,
              let result = String(data: bytes, encoding: .utf8) else {
            throw DictationError.recognitionFailed
        }
        return result.split(whereSeparator: \.isNewline).reduce("") {
            Transcript.join($0, $1.trimmingCharacters(in: .whitespaces))
        }
    }
}
