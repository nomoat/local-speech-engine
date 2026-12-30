import Darwin
import Foundation
import OSLog

/// The recognizer of one dictation.
protocol LiveRecognizing: AnyObject {
    func push(_ pcm: Data) throws
    /// No more audio follows. Waits at most `wait` seconds for the recognizer
    /// to leave, then stops it. The whole text, or nil when the recognizer
    /// failed: read the saved audio again. `early`: nobody waits for the
    /// second pass, so the text of a recognizer that had to be stopped counts
    /// when every utterance it began has ended.
    func finish(wait: TimeInterval, early: Bool) -> String?
}

/// What the recognizer did in a dictation. Numbers and names, never the text.
private let trace = Logger(subsystem: "com.nomoat.VoxtLocal", category: "recognizer")

/// One isolated asr-live process per dictation, including all its pauses.
/// The process reports events as JSON lines: an utterance begins, its text
/// grows, it ends, and its final text arrives. Only anonymous pipes carry
/// PCM and UTF-8. No user audio paths in arguments.
final class LocalSpeechStream: LiveRecognizing, @unchecked Sendable {
    private struct Utterance {
        var text = ""
        var ended = false
    }

    private let worker = Process()
    private let request: FileHandle
    private let text: (String) -> Void
    private let timeout = DispatchSource.makeTimerSource(queue: .global(qos: .userInitiated))
    private let left = DispatchSemaphore(value: 0)
    private let lock = NSLock()
    private var utterances: [Int: Utterance] = [:]
    private var whole = ""
    private var clean = false
    private var stopped = false

    init(executable: URL, arguments: [String], models: URL = SecondPass.modelDirectory,
         text: @escaping (String) -> Void) throws {
        let input = Pipe()
        let output = Pipe()
        request = input.fileHandleForWriting
        self.text = text
        // An engine crash must leave the recorder and its draft alive.
        guard fcntl(request.fileDescriptor, F_SETNOSIGPIPE, 1) != -1 else {
            throw DictationError.recognitionFailed
        }
        worker.executableURL = executable
        worker.arguments = arguments
        worker.environment = ["ASR_MODEL": models.path]
        worker.standardInput = input
        worker.standardOutput = output
        worker.standardError = FileHandle.nullDevice
        timeout.setEventHandler { [weak self] in self?.stop() }
        timeout.activate()
        do { try worker.run() } catch {
            timeout.cancel()
            throw error
        }
        let events = output.fileHandleForReading
        let process = worker, done = left
        Thread.detachNewThread { [weak self] in
            var buffer = Data()
            while true {
                let data = events.availableData
                if data.isEmpty { break }
                buffer.append(data)
                while let end = buffer.firstIndex(of: 0x0A) {
                    let line = buffer[buffer.startIndex..<end]
                    buffer.removeSubrange(buffer.startIndex...end)
                    self?.receive(Data(line))
                }
            }
            process.waitUntilExit()
            let complete = process.terminationReason == .exit && process.terminationStatus == 0
            if let self {
                self.lock.withLock { self.clean = complete }
            }
            done.signal()
        }
    }

    deinit {
        timeout.cancel()
        try? request.close()
        if worker.isRunning { worker.terminate() }
    }

    private func stop() {
        lock.withLock {
            guard worker.isRunning else { return }
            stopped = true
            kill(worker.processIdentifier, SIGKILL)
        }
    }

    private func receive(_ line: Data) {
        guard let event = try? JSONSerialization.jsonObject(with: line) as? [String: Any],
              let kind = event["event"] as? String, let id = event["sentence"] as? Int else { return }
        let value = (event["text"] as? String ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
        let update: String? = lock.withLock {
            var utterance = utterances[id] ?? Utterance()
            switch kind {
            case "partial":
                if !utterance.ended { utterance.text = value }
            case "end", "final":
                utterance.text = value
                utterance.ended = true
            default:
                break
            }
            utterances[id] = utterance
            let next = utterances.keys.sorted().reduce("") { Transcript.join($0, utterances[$1]?.text ?? "") }
            guard next != whole else { return nil }
            whole = next
            return next
        }
        if kind == "begin" {
            // What opened the utterance: the voice detector, or text that it did not hear.
            trace.notice("utterance=begin by=\(event["by"] as? String ?? "vad", privacy: .public)")
        }
        if kind == "final" {
            // Which text an utterance kept, and how long after its end. Never the text.
            let source = event["source"] as? String ?? "", reason = event["reason"] as? String ?? "none"
            let ms = event["ms"] as? Int ?? -1
            SecondPass.log.notice("utterance=final source=\(source, privacy: .public) reason=\(reason, privacy: .public) ms=\(ms, privacy: .public)")
        }
        if let update { text(update) }
    }

    func push(_ pcm: Data) throws {
        guard !pcm.isEmpty else { return }
        guard pcm.count.isMultiple(of: 2), pcm.count <= 640_000 else { throw DictationError.unsupportedAudio }
        // The recognizer reads faster than a person speaks. A write that
        // waits this long means it hangs.
        timeout.schedule(deadline: .now() + 6)
        defer { timeout.schedule(deadline: .distantFuture) }
        try request.write(contentsOf: pcm)
    }

    func finish(wait: TimeInterval, early: Bool) -> String? {
        timeout.schedule(deadline: .now() + wait)
        try? request.close()
        left.wait()
        timeout.schedule(deadline: .distantFuture)
        return lock.withLock {
            let ended = !utterances.values.contains { !$0.ended }
            let kept = clean || (early && stopped && ended)
            trace.notice("recognizer=left clean=\(self.clean, privacy: .public) stopped=\(self.stopped, privacy: .public) utterances=\(self.utterances.count, privacy: .public) kept=\(kept, privacy: .public)")
            return kept ? whole : nil
        }
    }
}

/// Accessed on the inference queue only. The recognizer consumes audio as
/// soon as it arrives. The saved audio is the fallback after a failure.
final class StreamingTranscript: @unchecked Sendable {
    private var recognizer: SegmentRecognizing
    private let draft: DictationDraft
    private let preview: (String) -> Void
    private var stream: LiveRecognizing?
    /// The text before the last change of language, and the text since then.
    private var earlier = ""
    private let latest = OSAllocatedUnfairLock(initialState: "")

    init(draft: DictationDraft, engine: SegmentRecognizing, preview: @escaping (String) -> Void) {
        self.draft = draft
        self.recognizer = engine
        self.preview = preview
    }

    func prepare() {
        latest.withLock { $0 = "" }
        stream = try? recognizer.openStream { [preview, earlier, latest] text in
            guard !text.isEmpty else { return }
            latest.withLock { $0 = text }
            DispatchQueue.main.async { preview(Transcript.join(earlier, text)) }
        }
    }

    /// Keep the text so far and continue with another recognizer.
    func change(to next: SegmentRecognizing) {
        let text = stream?.finish(wait: 3, early: true) ?? latest.withLock { $0 }
        earlier = Transcript.join(earlier, text)
        stream = nil
        recognizer = next
        if !earlier.isEmpty { DispatchQueue.main.async { [preview, earlier] in preview(earlier) } }
        prepare()
    }

    func append(_ data: Data) {
        // A recognizer that is gone answers every write with an error.
        try? stream?.push(data)
    }

    /// The text of the dictation. After a failure of the recognizer, the
    /// saved audio is read again, which gives the streaming text only.
    func finish(seconds: Double, wait: TimeInterval, early: Bool) -> Transcript? {
        let opened = stream != nil
        let live = stream?.finish(wait: wait, early: early)
        stream = nil
        if let live {
            return Transcript(id: draft.id, createdAt: draft.createdAt, text: Transcript.join(earlier, live),
                              duration: seconds, missing: 0)
        }
        // The saved audio holds both languages. One recognizer cannot read it again.
        if !earlier.isEmpty {
            return Transcript(id: draft.id, createdAt: draft.createdAt,
                              text: Transcript.join(earlier, latest.withLock { $0 }), duration: seconds, missing: 0)
        }
        trace.notice("recognizer=recovering opened=\(opened, privacy: .public)")
        return try? draft.collect(retrying: recognizer)
    }
}
