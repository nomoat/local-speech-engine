import Darwin
import Foundation

protocol LiveRecognizing: AnyObject {
    func push(_ pcm: Data) throws -> String
    func finishUtterance() throws -> String
}

/// One isolated recognizer per dictation, including all its pauses. Only
/// anonymous pipes carry PCM and UTF-8. No user audio paths in arguments.
final class LocalSpeechStream: LiveRecognizing {
    private let worker = Process()
    private let request: FileHandle
    private let response: FileHandle
    private let timeout = DispatchSource.makeTimerSource(queue: .global(qos: .userInitiated))

    init(executable: URL) throws {
        let input = Pipe()
        let output = Pipe()
        request = input.fileHandleForWriting
        response = output.fileHandleForReading
        // An engine crash must leave the recorder and its draft alive.
        guard fcntl(request.fileDescriptor, F_SETNOSIGPIPE, 1) != -1 else {
            throw DictationError.recognitionFailed
        }
        worker.executableURL = executable
        worker.arguments = ["--stream"]
        worker.environment = [:]
        worker.standardInput = input
        worker.standardOutput = output
        worker.standardError = FileHandle.nullDevice
        timeout.setEventHandler { [weak worker] in
            guard let worker, worker.isRunning else { return }
            kill(worker.processIdentifier, SIGKILL)
        }
        timeout.activate()
        do { try worker.run() } catch {
            timeout.cancel()
            throw error
        }
    }

    deinit {
        timeout.cancel()
        try? request.close()
        try? response.close()
        if worker.isRunning { worker.terminate() }
    }

    func push(_ pcm: Data) throws -> String {
        guard !pcm.isEmpty, pcm.count.isMultiple(of: 2), pcm.count <= 640_000 else {
            throw DictationError.unsupportedAudio
        }
        return try exchange(pcm)
    }

    func finishUtterance() throws -> String { try exchange(Data()) }

    private func read(_ count: Int) throws -> Data {
        var data = Data()
        while data.count < count {
            guard let next = try response.read(upToCount: count - data.count), !next.isEmpty else {
                throw DictationError.recognitionFailed
            }
            data.append(next)
        }
        return data
    }

    private func exchange(_ pcm: Data) throws -> String {
        guard worker.isRunning else { throw DictationError.recognitionFailed }
        timeout.schedule(deadline: .now() + 6)
        defer { timeout.schedule(deadline: .distantFuture) }
        var length = UInt32(pcm.count).littleEndian
        var packet = withUnsafeBytes(of: &length) { Data($0) }
        packet.append(pcm)
        try request.write(contentsOf: packet)
        let header = try read(4)
        let size = header.withUnsafeBytes { Int(UInt32(littleEndian: $0.loadUnaligned(as: UInt32.self))) }
        guard size <= 1_048_576, let text = String(data: try read(size), encoding: .utf8) else {
            throw DictationError.recognitionFailed
        }
        return text.trimmingCharacters(in: .whitespacesAndNewlines)
    }
}

/// Accessed on the inference queue only. The engine consumes audio as soon
/// as it arrives. A sealed file is a checkpoint, or a fallback after a crash.
final class StreamingTranscript: @unchecked Sendable {
    private let recognizer: SegmentRecognizing
    private let draft: DictationDraft
    private let preview: (String) -> Void
    private var stream: LiveRecognizing?
    private var committed = ""
    private var partial = ""
    private var failed = false

    init(draft: DictationDraft, engine: SegmentRecognizing, preview: @escaping (String) -> Void) {
        self.draft = draft
        self.recognizer = engine
        self.preview = preview
    }

    func prepare() {
        stream = try? recognizer.openStream()
    }

    func append(_ data: Data) {
        guard let stream else { return }
        do {
            let update = try stream.push(data)
            if !failed && update != partial {
                partial = update
                publish(Transcript.join(committed, update))
            }
        } catch {
            self.stream = nil
        }
    }

    func seal(_ file: URL) {
        let final: String?
        if let stream, let result = try? stream.finishUtterance() {
            final = result
            // If persistence fails, keep the original PCM for recovery.
            do { try draft.save(result, for: file) } catch { failed = true }
        } else {
            stream = nil
            final = try? draft.process(file, with: recognizer)
            prepare()
        }
        if let final {
            committed = Transcript.join(committed, final)
            if !failed && final != partial { publish(committed) }
        } else {
            failed = true
        }
        partial = ""
    }

    private func publish(_ text: String) {
        guard !text.isEmpty else { return }
        DispatchQueue.main.async { [preview] in preview(text) }
    }
}
