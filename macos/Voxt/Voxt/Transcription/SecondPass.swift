import Darwin
import Foundation
import OSLog

/// The audio of one dictation, on its way to the second recognition pass.
protocol PolishSession: AnyObject {
    func append(_ pcm: Data)
    /// No more audio follows. Never waits.
    func end()
    /// The whole dictation, recognized again. Nil means: keep the streaming text.
    func result(timeout: TimeInterval) -> String?
    func cancel()
}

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

    static var weights: URL {
        LocalStorage.home.appendingPathComponent("SecondPass", isDirectory: true)
    }

    static func installed(at folder: URL = weights) -> Bool {
        (0..<16).allSatisfy {
            FileManager.default.fileExists(atPath: folder.appendingPathComponent("1_0_0_0_\($0).metal.weight").path)
        }
    }

    /// The second pass adds punctuation and writes numbers as digits, so the
    /// two texts differ. A result with far less or far more text than the
    /// streaming one lost speech or invented it: keep the streaming text.
    static func accepts(_ polished: String, for streaming: String) -> Bool {
        func size(_ text: String) -> Int {
            text.unicodeScalars.reduce(0) { $0 + (CharacterSet.alphanumerics.contains($1) ? 1 : 0) }
        }
        let before = size(streaming), after = size(polished)
        return before > 0 && after > 0 && after <= 2 * before + 4 && before <= 2 * after + 4
    }
}

/// The second-pass recognizer runs in its own process and keeps the model
/// loaded between dictations. Only anonymous pipes carry PCM and text. A
/// failure of this process never costs the streaming text.
final class SecondPassEngine: @unchecked Sendable {
    private let python: URL
    private let script: URL
    private let weights: URL
    private let idle: TimeInterval
    private let state = NSCondition()
    private let writes = DispatchQueue(label: "VoxtLocal.second-pass", qos: .userInitiated)
    private var worker: Process?
    private var request: FileHandle?
    private var generation = 0
    private var counter = 0
    private var pending: Set<Int> = []
    private var outcomes: [Int: String?] = [:]
    private var rest: DispatchWorkItem?

    /// `idle`: how long the model stays in memory after the last dictation.
    init(python: URL, script: URL, weights: URL, idle: TimeInterval) {
        self.python = python
        self.script = script
        self.weights = weights
        self.idle = idle
    }

    convenience init?(bundle: Bundle = .main, weights: URL = SecondPass.weights, idle: TimeInterval = 600) {
        let home = bundle.bundleURL.appendingPathComponent("Contents/Resources/SecondPass")
        let python = home.appendingPathComponent("python/bin/voxt-second-pass")
        let script = home.appendingPathComponent("nonstream/serve.py")
        guard FileManager.default.isExecutableFile(atPath: python.path),
              FileManager.default.fileExists(atPath: script.path) else { return nil }
        self.init(python: python, script: script, weights: weights, idle: idle)
    }

    deinit {
        try? request?.close()
        if let worker, worker.isRunning { worker.terminate() }
    }

    var installed: Bool { SecondPass.installed(at: weights) }

    /// The recognizer process, while the model is loaded.
    var processIdentifier: pid_t? {
        state.lock()
        defer { state.unlock() }
        return worker?.isRunning == true ? worker?.processIdentifier : nil
    }

    func begin(hotwords: [String]) -> PolishSession? {
        guard installed else { return nil }
        state.lock()
        defer { state.unlock() }
        rest?.cancel()
        rest = nil
        if request == nil || worker?.isRunning != true {
            retire(force: true)
            guard start() else { return nil }
        }
        counter += 1
        guard let header = try? JSONSerialization.data(withJSONObject: ["id": counter, "hotwords": hotwords]) else {
            return nil
        }
        pending.insert(counter)
        let session = Session(engine: self, id: counter, generation: generation)
        send("S", header, generation)
        return session
    }

    /// Called with the lock held.
    private func start() -> Bool {
        let input = Pipe(), output = Pipe()
        let process = Process()
        process.executableURL = python
        process.arguments = ["-I", "-B", script.path, "--weights", weights.path]
        process.environment = [:]
        process.standardInput = input
        process.standardOutput = output
        process.standardError = FileHandle.nullDevice
        // A crash of the recognizer must not end the application.
        guard fcntl(input.fileHandleForWriting.fileDescriptor, F_SETNOSIGPIPE, 1) != -1,
              (try? process.run()) != nil else { return false }
        generation += 1
        worker = process
        request = input.fileHandleForWriting
        let current = generation
        let answers = output.fileHandleForReading
        Thread.detachNewThread { [weak self] in
            var buffer = Data()
            while true {
                let data = answers.availableData
                if data.isEmpty { break }
                buffer.append(data)
                while let end = buffer.firstIndex(of: 0x0A) {
                    let line = buffer[buffer.startIndex..<end]
                    buffer.removeSubrange(buffer.startIndex...end)
                    self?.receive(Data(line))
                }
            }
            self?.stopped(current)
        }
        return true
    }

    private func receive(_ line: Data) {
        guard let object = try? JSONSerialization.jsonObject(with: line) as? [String: Any],
              let id = object["id"] as? Int else { return }
        state.lock()
        if pending.contains(id) {
            outcomes[id] = .some(object["text"] as? String)
            state.broadcast()
        }
        state.unlock()
    }

    private func stopped(_ old: Int) {
        state.lock()
        if generation == old { retire(force: false) }
        state.unlock()
    }

    /// Called with the lock held. Every dictation that still waits keeps its
    /// streaming text. Frames of an old recognizer never reach a new one.
    private func retire(force: Bool) {
        if force, let worker, worker.isRunning { kill(worker.processIdentifier, SIGKILL) }
        if let request { writes.async { try? request.close() } }
        request = nil
        worker = nil
        generation += 1
        for id in pending where outcomes[id] == nil { outcomes[id] = .some(nil) }
        state.broadcast()
    }

    /// Called with the lock held. A frame for a recognizer that is gone is dropped.
    private func send(_ kind: Character, _ payload: Data = Data(), _ target: Int) {
        guard target == generation, let request else { return }
        var length = UInt32(payload.count).littleEndian
        var frame = Data([kind.asciiValue ?? 0])
        withUnsafeBytes(of: &length) { frame.append(contentsOf: $0) }
        frame.append(payload)
        writes.async { try? request.write(contentsOf: frame) }
    }

    /// Called with the lock held. Free the model's memory when nobody dictates.
    private func settle(_ id: Int) {
        pending.remove(id)
        outcomes[id] = nil
        guard pending.isEmpty else { return }
        rest?.cancel()
        let item = DispatchWorkItem { [weak self] in
            guard let self else { return }
            self.state.lock()
            // The recognizer leaves by itself when its input closes.
            if self.pending.isEmpty { self.retire(force: false) }
            self.state.unlock()
        }
        rest = item
        DispatchQueue.global(qos: .utility).asyncAfter(deadline: .now() + idle, execute: item)
    }

    private final class Session: PolishSession {
        private weak var engine: SecondPassEngine?
        private let id: Int
        private let generation: Int
        private var open = true
        private var endedAt: TimeInterval = 0

        init(engine: SecondPassEngine, id: Int, generation: Int) {
            self.engine = engine
            self.id = id
            self.generation = generation
        }

        deinit { cancel() }

        func append(_ pcm: Data) {
            guard let engine, !pcm.isEmpty else { return }
            engine.state.lock()
            if open { engine.send("A", pcm, generation) }
            engine.state.unlock()
        }

        func end() {
            guard let engine else { return }
            engine.state.lock()
            if open, endedAt == 0 {
                endedAt = ProcessInfo.processInfo.systemUptime
                engine.send("E", Data(), generation)
            }
            engine.state.unlock()
        }

        func result(timeout: TimeInterval) -> String? {
            end()
            guard let engine else { return nil }
            engine.state.lock()
            defer { engine.state.unlock() }
            guard open else { return nil }
            open = false
            let deadline = Date(timeIntervalSinceNow: timeout)
            while engine.outcomes[id] == nil, engine.state.wait(until: deadline) {}
            let ms = Int((ProcessInfo.processInfo.systemUptime - endedAt) * 1000)
            guard let outcome = engine.outcomes[id] else {
                // Too slow or stuck. The next dictation starts a new recognizer.
                SecondPass.log.notice("second_pass=timeout ms=\(ms, privacy: .public)")
                if engine.generation == generation { engine.retire(force: true) }
                engine.settle(id)
                return nil
            }
            SecondPass.log.notice("second_pass=\(outcome == nil ? "failed" : "answered", privacy: .public) ms=\(ms, privacy: .public)")
            engine.settle(id)
            return outcome
        }

        func cancel() {
            guard let engine else { return }
            engine.state.lock()
            if open {
                open = false
                engine.send("C", Data(), generation)
                engine.settle(id)
            }
            engine.state.unlock()
        }
    }
}
