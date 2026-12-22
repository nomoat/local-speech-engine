import Foundation

enum DictationError: Error {
    case missingEngine, unsupportedAudio, recognitionFailed, invalidDraft, storage, inputDevice
}

protocol SegmentRecognizing {
    func recognize(_ pcm: URL) throws -> String
    func openStream() throws -> LiveRecognizing?
}

extension SegmentRecognizing {
    func openStream() throws -> LiveRecognizing? { nil }
}

/// The only recognizer. A separate process isolates failures from the recorder.
struct LocalEngine: SegmentRecognizing {
    let executable: URL

    init(bundle: Bundle = .main) {
        executable = bundle.bundleURL.appendingPathComponent("Contents/Helpers/asr-engine")
    }

    init(executable: URL) { self.executable = executable }

    func openStream() throws -> LiveRecognizing? {
        try LocalSpeechStream(executable: executable)
    }

    func recognize(_ pcm: URL) throws -> String {
        guard FileManager.default.isExecutableFile(atPath: executable.path) else {
            throw DictationError.missingEngine
        }
        let process = Process()
        process.executableURL = executable
        process.arguments = [pcm.path]
        process.environment = [:]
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
        return result.trimmingCharacters(in: .whitespacesAndNewlines)
    }
}
