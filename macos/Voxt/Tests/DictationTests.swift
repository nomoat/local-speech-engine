import AVFoundation
import Foundation

struct CheckFailed: Error, CustomStringConvertible { let description: String }

func check(_ ok: Bool, _ what: String) throws {
    if !ok { throw CheckFailed(description: what) }
}

struct FailingEngine: SegmentRecognizing {
    func recognize(_ pcm: URL) throws -> String { throw DictationError.recognitionFailed }
}

final class CountingEngine: SegmentRecognizing {
    var calls = 0
    let engine: LocalEngine
    init(_ engine: LocalEngine) { self.engine = engine }
    func recognize(_ pcm: URL) throws -> String { calls += 1; return try engine.recognize(pcm) }
}

/// The first worker deliberately dies. Subsequent checkpoints must return
/// to streaming without losing the PCM captured before the crash.
final class CrashOnce: SegmentRecognizing {
    private let engine: LocalEngine
    var streams = 0
    var recoveries = 0
    init(_ engine: LocalEngine) { self.engine = engine }
    func openStream() throws -> LiveRecognizing? {
        streams += 1
        if streams == 1 {
            return try LocalSpeechStream(executable: URL(fileURLWithPath: CommandLine.arguments[0]))
        }
        return try engine.openStream()
    }
    func recognize(_ pcm: URL) throws -> String {
        recoveries += 1
        return try engine.recognize(pcm)
    }
}

/// Stands in for the second-pass recognizer.
final class FakePolish: PolishSession {
    private let lock = NSLock()
    private let text: String?
    private(set) var bytes = 0
    private(set) var ended = false
    private(set) var canceled = false
    init(_ text: String?) { self.text = text }
    func append(_ pcm: Data) { lock.withLock { bytes += pcm.count } }
    func end() { lock.withLock { ended = true } }
    func result(timeout: TimeInterval) -> String? { text }
    func cancel() { lock.withLock { canceled = true } }
}

/// Drive the same recording lifecycle without asking for microphone access.
final class TestInput: MicrophoneInput {
    var receive: (@Sendable (AVAudioPCMBuffer) -> Void)?
    var ready: ((Bool) -> Void)?
    var stopped = false
    func start(device: String, receive: @escaping @Sendable (AVAudioPCMBuffer) -> Void,
               ready: @escaping (Bool) -> Void) {
        self.receive = receive
        self.ready = ready
    }
    func stop() { stopped = true }
}

@main
struct DictationTests {
    static let manager = FileManager.default
    static let samples = URL(fileURLWithPath: CommandLine.arguments[1])
    static let engine = LocalEngine(executable: URL(fileURLWithPath: CommandLine.arguments[2]))

    static func audio(_ i: Int) throws -> Data {
        try Data(contentsOf: samples.appendingPathComponent("public_0\(i).pcm"))
    }

    static func expected(_ i: Int) throws -> String {
        try JSONDecoder().decode(String.self, from: Data(contentsOf: samples.appendingPathComponent("public_0\(i).expected.json")))
            .trimmingCharacters(in: .whitespacesAndNewlines)
    }

    // Use an actual SIGKILL, not a simulated stop or a normal deinitialization.
    static func crash(in home: URL) throws {
        let draft = try DictationDraft.start(in: home)
        let writer = PCMWriter(draft: draft) { _ in }
        try writer.append(audio(1))
        try writer.seal()
        _ = try draft.process(draft.file(0), with: engine)
        try writer.append(audio(2))
        kill(getpid(), SIGKILL)
    }

    @MainActor
    static func recovery(in home: URL) throws {
        let child = Process()
        child.executableURL = URL(fileURLWithPath: CommandLine.arguments[0])
        child.arguments = [samples.path, engine.executable.path, home.path]
        try child.run()
        child.waitUntilExit()
        try check(child.terminationReason == .uncaughtSignal && child.terminationStatus == SIGKILL, "child crash")
        let pending = try DictationDraft.pending(in: home)
        try check(pending.count == 1, "find interrupted recording")
        let draft = pending[0]
        let first = try draft.collect(retrying: FailingEngine())
        try check(first.text == expected(1) && first.missing == 1, "partial result")
        let history = TranscriptionHistoryStore(home: home)
        try history.commit(first, draft: draft, interrupted: true)
        try check(try DictationDraft.pending(in: home).count == 1, "keep pending PCM")
        let retry = CountingEngine(engine)
        let full = try draft.collect(retrying: retry)
        try check(full.text == expected(1) + expected(2) && full.missing == 0 && retry.calls == 1, "retry tail only")
        try history.commit(full, draft: draft, interrupted: true)
        let restored = TranscriptionHistoryStore(home: home)
        try check(restored.entries.count == 1 && restored.entries.first?.text == full.text, "no history duplication")
        try check(try DictationDraft.pending(in: home).isEmpty, "remove completed recordings")
        let file = home.appendingPathComponent("transcription-history.json")
        let mode = try manager.attributesOfItem(atPath: file.path)[.posixPermissions] as? NSNumber
        try check(mode?.intValue == 0o600, "private history permissions")
        print("PASS  killed process, incomplete recognition, restart, idempotent retry and private history")
    }

    @MainActor
    static func corruptHistory(in home: URL) throws {
        let draft = try DictationDraft.start(in: home)
        try audio(3).write(to: draft.file(0))
        let file = home.appendingPathComponent("transcription-history.json")
        let original = Data("incomplete".utf8)
        try original.write(to: file)
        let history = TranscriptionHistoryStore(home: home)
        let result = try draft.collect(retrying: engine)
        do {
            try history.commit(result, draft: draft, interrupted: false)
            throw CheckFailed(description: "overwrote unreadable history")
        } catch DictationError.storage {}
        try check(try Data(contentsOf: file) == original, "preserve unreadable history")
        try check(try DictationDraft.pending(in: home).count == 1, "keep unsaved recording")
        print("PASS  history write failure retains audio and original history")
    }

    static func segmentation(in home: URL) throws {
        let draft = try DictationDraft.start(in: home)
        var sealed: [URL] = []
        let writer = PCMWriter(draft: draft) { sealed.append($0) }
        let input = Data(repeating: 0x46, count: 2 * (PCMWriter.maximumSamples * 5 + 337))
        var offset = 0
        while offset < input.count {
            let end = min(input.count, offset + 1478)
            try writer.append(input[offset..<end])
            offset = end
        }
        try writer.seal()
        let combined = try sealed.map { try Data(contentsOf: $0) }.reduce(Data(), +)
        try check(sealed.count == 6 && input == combined, "long uninterrupted audio byte equality")
        try check(try Data(contentsOf: sealed[5]).count == 674, "tiny tail")
        _ = try draft.process(sealed[5], with: engine)
        try check(try Data(contentsOf: sealed[5]).count == 674, "no mutation when padding")
        try draft.remove()
        print("PASS  100 s of continuous speech-like PCM, exact samples across 6 files, sub-100 ms tail")
    }

    static func checkConversion() throws {
        for rate in [16_000.0, 44_100.0, 48_000.0] {
            let format = AVAudioFormat(standardFormatWithSampleRate: rate, channels: 2)!
            let converter = try PCMConverter(input: format)
            var outputCount = 0
            for _ in 0..<50 {
                let size = AVAudioFrameCount(rate / 50)
                let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: size)!
                buffer.frameLength = size
                for ch in 0..<2 {
                    for i in 0..<Int(size) { buffer.floatChannelData![ch][i] = 0.11 }
                }
                let (bytes, level) = try converter.convert(buffer)
                try check(level > 0.15, "input level")
                outputCount += bytes.count / 2
            }
            outputCount += try converter.convert(nil).0.count / 2
            try check(abs(outputCount - 16_000) < 64, "conversion from \(rate) gave \(outputCount) frames")
        }
        print("PASS  stereo hardware buffers at 16, 44.1 and 48 kHz converted to mono 16 kHz")
    }

    /// Use the actual AVAudioInputNode tap, but set offline mode *before*
    /// accessing any nodes, so this test cannot open an audio device.
    @MainActor
    static func offlineInput(in home: URL) async throws {
        let audioEngine = AVAudioEngine()
        let format = AVAudioFormat(standardFormatWithSampleRate: 16_000, channels: 1)!
        let frames: AVAudioFrameCount = 160 // 10 ms
        try audioEngine.enableManualRenderingMode(.offline, format: format, maximumFrameCount: frames)
        try check(audioEngine.isInManualRenderingMode, "manual audio rendering")
        let node = audioEngine.inputNode
        let pcm = try audio(1)
        let samples = pcm.withUnsafeBytes { $0.bindMemory(to: Int16.self).map { Float($0) / 32_768 } }
        let source = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: frames)!
        let output = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: frames)!
        var offset = 0
        let connected = node.setManualRenderingInputPCMFormat(format) { requested in
            guard requested <= frames else { return nil }
            source.frameLength = requested
            for i in 0..<Int(requested) {
                source.floatChannelData![0][i] = offset < samples.count ? samples[offset] : 0
                offset += 1
            }
            return source.audioBufferList
        }
        try check(connected, "public sample input")
        if #available(macOS 27, *) {
            try audioEngine.connectNode(node, to: audioEngine.mainMixerNode, format: format)
        } else {
            audioEngine.connect(node, to: audioEngine.mainMixerNode, format: format)
        }
        let input = TestInput()
        let draft = try DictationDraft.start(in: home)
        let recorder = LocalTranscriber(draft: draft, recognizer: engine) { input }
        var interrupted = false
        var seconds = 0
        recorder.startRecording(device: "", level: { _, time in seconds = time }, preview: { _ in },
                                connecting: {}, interrupted: { _ in interrupted = true })
        guard let receive = input.receive else { throw CheckFailed(description: "missing receiver") }
        if #available(macOS 27, *) {
            try node.installAudioTap(onBus: 0, bufferSize: 1024, format: nil) { buffer, _ in
                receive(AVAudioPCMBuffer(copying: buffer))
            }
        } else {
            node.installTap(onBus: 0, bufferSize: 1024, format: nil) { buffer, _ in receive(buffer) }
        }
        defer {
            node.removeTap(onBus: 0)
            audioEngine.stop()
        }
        audioEngine.prepare()
        try audioEngine.start()
        input.ready?(true)
        for tick in 0..<500 {
            if tick == 9 {
                NotificationCenter.default.post(name: .AVAudioEngineConfigurationChange, object: audioEngine)
            }
            try check(try audioEngine.renderOffline(frames, to: output) == .success, "render public sample")
            if tick.isMultiple(of: 4) { try await Task.sleep(nanoseconds: 3_000_000) }
        }
        for _ in 0..<100 where seconds < 5 { try await Task.sleep(nanoseconds: 5_000_000) }
        try check(audioEngine.isRunning && seconds == 5 && !interrupted && !input.stopped,
                  "audio continued after startup notification")
        let (result, failed): (Transcript?, Bool) = await withCheckedContinuation { continuation in
            recorder.stopRecording { continuation.resume(returning: ($0, $1)) }
        }
        try check(!failed && result?.text == expected(1) && result?.missing == 0, "rendered transcript")
        print("PASS  AVAudioEngine offline input tap, configuration change at 90 ms, 5 s and exact public transcript")
    }

    @MainActor
    static func bluetooth(in home: URL) async throws {
        var inputs = [TestInput]()
        var failed: Bool?
        var levels = 0
        func makeRecorder(_ name: String) throws -> LocalTranscriber {
            inputs.removeAll()
            failed = nil
            levels = 0
            let draft = try DictationDraft.start(in: home.appendingPathComponent(name))
            let recorder = LocalTranscriber(draft: draft, recognizer: engine) {
                let source = TestInput()
                inputs.append(source)
                return source
            }
            recorder.startRecording(device: "", level: { _, _ in levels += 1 }, preview: { _ in },
                                    connecting: {}, interrupted: { failed = $0 })
            return recorder
        }
        func stop(_ recorder: LocalTranscriber) async throws -> Transcript {
            let pair: (Transcript?, Bool) = await withCheckedContinuation { continuation in
                recorder.stopRecording { continuation.resume(returning: ($0, $1)) }
            }
            guard let result = pair.0, !pair.1 else { throw CheckFailed(description: "stream did not finish") }
            return result
        }
        let pcm = try audio(1)
        let format = AVAudioFormat(commonFormat: .pcmFormatInt16, sampleRate: 16_000,
                                   channels: 1, interleaved: false)!
        func buffer(_ range: Range<Int>) -> AVAudioPCMBuffer {
            let result = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(range.count / 2))!
            result.frameLength = result.frameCapacity
            _ = pcm.copyBytes(to: UnsafeMutableRawBufferPointer(start: result.int16ChannelData![0],
                                                                count: range.count), from: range)
            return result
        }
        let first = buffer(0..<16_000)
        let last = buffer(16_000..<pcm.count)
        let recorder = try makeRecorder("route")
        inputs[0].ready?(true)
        try await Task.sleep(nanoseconds: 90_000_000)
        NotificationCenter.default.post(name: .AVAudioEngineConfigurationChange, object: nil)
        recorder.checkInput()
        inputs[0].receive?(first)
        for _ in 0..<100 where levels == 0 { try await Task.sleep(nanoseconds: 5_000_000) }
        try check(failed == nil && levels > 0 && inputs.count == 1 && !inputs[0].stopped, "90 ms route change")
        recorder.checkInput(at: .infinity) // real callback stall
        try check(inputs[0].stopped && failed == nil, "stall causes reconnect")
        inputs[0].receive?(first) // retired callback while waiting to reconnect
        recorder.checkInput(at: .infinity)
        try check(inputs.count == 2, "replacement input")
        inputs[0].ready?(false)
        inputs[0].receive?(first)
        inputs[1].ready?(true)
        inputs[1].receive?(last)
        let full = try await stop(recorder)
        let files = try manager.contentsOfDirectory(at: recorder.draft.directory, includingPropertiesForKeys: nil)
            .filter { $0.pathExtension == "pcm" }.sorted { $0.path < $1.path }
        let recorded = try files.map { try Data(contentsOf: $0) }.reduce(Data(), +)
        try check(recorded == pcm, "reconnected audio byte equality")
        try check(failed == nil && full.text == expected(1) && full.missing == 0, "one complete transcript")
        recorder.checkInput(at: .infinity)
        try check(inputs.count == 2 && inputs[1].stopped, "no restart after stop")

        let switching = try makeRecorder("formats")
        inputs[0].ready?(true)
        for rate in [48_000.0, 16_000.0, 44_100.0] {
            let audioFormat = AVAudioFormat(standardFormatWithSampleRate: rate, channels: rate == 16_000 ? 1 : 2)!
            let silence = AVAudioPCMBuffer(pcmFormat: audioFormat, frameCapacity: AVAudioFrameCount(rate))!
            silence.frameLength = silence.frameCapacity
            for ch in 0..<Int(audioFormat.channelCount) {
                silence.floatChannelData![ch].initialize(repeating: 0, count: Int(silence.frameLength))
            }
            inputs[0].receive?(silence)
        }
        let quiet = try await stop(switching)
        try check(failed == nil && abs(quiet.duration - 3.0) < 0.01, "live rate and channel change")

        let earlyStop = try makeRecorder("cancel")
        let empty = try await stop(earlyStop)
        inputs[0].ready?(false)
        inputs[0].receive?(first)
        earlyStop.checkInput(at: .infinity)
        try check(failed == nil && empty.duration == 0 && inputs.count == 1 && inputs[0].stopped,
                  "stop while Bluetooth is opening")

        let unavailable = try makeRecorder("unavailable")
        for i in 0..<4 {
            try check(inputs.count == i + 1, "bounded retry count")
            inputs[i].ready?(false)
            if i < 3 { unavailable.checkInput(at: .infinity) }
        }
        try check(failed == true && inputs.allSatisfy { $0.stopped }, "failed mic startup")
        _ = try await stop(unavailable)
        let lost = try makeRecorder("lost")
        inputs[0].ready?(true)
        inputs[0].receive?(first)
        for _ in 0..<100 where levels == 0 { try await Task.sleep(nanoseconds: 5_000_000) }
        for _ in 0..<7 { lost.checkInput(at: .infinity) }
        try check(failed == false && inputs.count == 4, "loss after speech preserves partial draft")
        let partial = try await stop(lost)
        try check(partial.duration == 0.5 && partial.missing == 0, "partial result collected")
        print("PASS  Bluetooth startup +90 ms, stalls, late callbacks, format changes, cancel and bounded retries")
    }

    @MainActor
    static func liveDictation(in home: URL, rate: Double) async throws {
        let draft = try DictationDraft.start(in: home)
        var pcm = try audio(1)
        if rate == 48_000 {
            // A 48 kHz mono fixture exercises the production resampler and
            // the selected device buffer cadence without accessing the mic.
            pcm = pcm.withUnsafeBytes { raw -> Data in
                var expanded = [Int16]()
                for value in raw.bindMemory(to: Int16.self) {
                    expanded.append(contentsOf: [value, value, value])
                }
                return expanded.withUnsafeBytes { Data($0) }
            }
        }
        let expectedText = try expected(1)
        let format = AVAudioFormat(commonFormat: .pcmFormatInt16, sampleRate: rate,
                                   channels: 1, interleaved: false)!
        var updates = [String]()
        var failed = false
        let clock = ProcessInfo.processInfo
        let start = clock.systemUptime
        var first: Int?
        let stream = RecordingStream(draft: draft, engine: engine, level: { _, _ in }, preview: { text in
            if first == nil { first = Int((clock.systemUptime - start) * 1000) }
            updates.append(text)
        }, failure: { failed = true })
        let receive = stream.receiver()
        for offset in stride(from: 0, to: pcm.count, by: Int(QueueMicrophone.bufferBytes(rate: rate))) {
            let count = min(Int(QueueMicrophone.bufferBytes(rate: rate)), pcm.count - offset)
            let due = start + Double(offset + count) / (rate * 2) - clock.systemUptime
            if due > 0 { try await Task.sleep(nanoseconds: UInt64(due * 1e9)) }
            let block = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(count / 2))!
            block.frameLength = block.frameCapacity
            _ = pcm.copyBytes(to: UnsafeMutableRawBufferPointer(start: block.int16ChannelData![0], count: count),
                              from: offset..<(offset + count))
            receive(block)
        }
        try check(updates.count > 2 && !manager.fileExists(atPath: draft.file(0)
            .deletingPathExtension().appendingPathExtension("txt").path), "live updates before first checkpoint")
        let stop = clock.systemUptime
        let (collected, interrupted): (Transcript?, Bool) = await withCheckedContinuation { continuation in
            stream.finish { continuation.resume(returning: ($0, $1)) }
        }
        guard let result = collected, let first else { throw CheckFailed(description: "no streaming output") }
        try check(!failed && !interrupted && result.text == expectedText && result.missing == 0, "stream final")
        try check(updates.last == result.text && zip(updates, updates.dropFirst()).allSatisfy {
            $1.hasPrefix($0) && $1 != $0
        }, "streamed only new text")
        let history = TranscriptionHistoryStore(home: home)
        try history.commit(result, draft: draft, interrupted: false)
        let ms = Int((clock.systemUptime - stop) * 1000)
        print("PASS  \(Int(rate)) Hz, 20 ms paced PCM, first text \(first) ms, \(updates.count) updates, stop through history \(ms) ms")
    }

    @MainActor
    static func workerFailure(in home: URL) throws {
        let draft = try DictationDraft.start(in: home)
        let service = CrashOnce(engine)
        let runner = StreamingTranscript(draft: draft, engine: service, preview: { _ in })
        runner.prepare()
        let writer = PCMWriter(draft: draft, samplesReady: runner.append, sealed: runner.seal)
        for index in 1...2 {
            let pcm = try audio(index)
            try writer.append(pcm.prefix(640))
            try writer.append(pcm.dropFirst(640))
            try writer.seal()
        }
        let result = try draft.collect()
        try check(service.streams == 2 && service.recoveries == 1 && result.missing == 0,
                  "restart only the crashed helper")
        try check(try result.text == expected(1) + expected(2), "worker failure recovered")
        print("PASS  SIGKILL streaming worker mid-input, exact checkpoint recovery, next utterance live")
    }

    @MainActor
    static func longRecording(in home: URL) async throws {
        let draft = try DictationDraft.start(in: home)
        let format = AVAudioFormat(commonFormat: .pcmFormatInt16, sampleRate: 16_000, channels: 1, interleaved: false)!
        var failed = false
        var previews = 0
        let stream = RecordingStream(draft: draft, engine: engine,
                                         level: { _, _ in }, preview: { _ in previews += 1 },
                                         failure: { failed = true })
        let receive = stream.receiver()
        var input = Data()
        var wanted = ""
        for _ in 0..<10 {
            for i in 1...3 {
                input.append(try audio(i))
                input.append(Data(count: 25_600))
                wanted += try expected(i)
            }
        }
        var offset = 0
        while offset < input.count {
            let count = min(2048, input.count - offset)
            let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(count / 2))!
            buffer.frameLength = buffer.frameCapacity
            _ = input.copyBytes(to: UnsafeMutableRawBufferPointer(start: buffer.int16ChannelData![0], count: count),
                                from: offset..<(offset + count))
            receive(buffer)
            offset += count
        }
        let (collected, interrupted): (Transcript?, Bool) = await withCheckedContinuation { continuation in
            stream.finish { continuation.resume(returning: ($0, $1)) }
        }
        guard let result = collected else { throw CheckFailed(description: "collect long") }
        try check(!failed && !interrupted && result.missing == 0, "long capture health")
        try check(abs(result.duration - Double(input.count) / 32_000) < 0.01, "long capture duration")
        let body = result.text.filter { $0.isLetter }
        let reference = wanted.filter { $0.isLetter }
        try check(body == reference && previews > 60, "long transcription (\(previews) chunks): \(body.prefix(120))")
        let history = TranscriptionHistoryStore(home: home)
        try history.commit(result, draft: draft, interrupted: false)
        try check(history.entries.first?.text == result.text, "long history")
        print("PASS  \(result.duration) seconds, \(previews) partial updates, all \(body.count) Chinese characters in sequence")
    }

    /// One whole dictation from PCM, without the microphone.
    @MainActor
    static func dictate(_ pcm: Data, in home: URL, polish: PolishSession?, wanted: Bool = true) async throws -> Transcript {
        let draft = try DictationDraft.start(in: home)
        let format = AVAudioFormat(commonFormat: .pcmFormatInt16, sampleRate: 16_000, channels: 1, interleaved: false)!
        var failed = false
        let stream = RecordingStream(draft: draft, engine: engine, polish: polish, level: { _, _ in },
                                     preview: { _ in }, failure: { failed = true })
        let receive = stream.receiver()
        var offset = 0
        while offset < pcm.count {
            let count = min(2048, pcm.count - offset)
            let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(count / 2))!
            buffer.frameLength = buffer.frameCapacity
            _ = pcm.copyBytes(to: UnsafeMutableRawBufferPointer(start: buffer.int16ChannelData![0], count: count),
                              from: offset..<(offset + count))
            receive(buffer)
            offset += count
        }
        let (collected, interrupted): (Transcript?, Bool) = await withCheckedContinuation { continuation in
            stream.finish(polish: wanted) { continuation.resume(returning: ($0, $1)) }
        }
        guard let result = collected, !failed, !interrupted, result.missing == 0 else {
            throw CheckFailed(description: "dictation from PCM")
        }
        return result
    }

    @MainActor
    static func polishing(in home: URL) async throws {
        try check(Hotwords.parse("\u{5F20}\u{73CA}, \u{674E}\u{601D}\u{9F50}\n\u{5F20}\u{73CA}\u{FF1B}<b>\u{FF0C}  \r\n\u{5E94}\u{8BFA} ") == ["\u{5F20}\u{73CA}", "\u{674E}\u{601D}\u{9F50}", "\u{5E94}\u{8BFA}"], "hotword list")
        let many = Hotwords.parse((0..<80).map { "\u{540D}\u{5B57}\($0)" }.joined(separator: "\n"))
        try check(many.count > 30 && many.joined(separator: "\u{3001}").unicodeScalars.count <= Hotwords.limit, "hotword limit")
        let said = try expected(1)
        try check(SecondPass.accepts(said + "\u{3002}", for: said) && SecondPass.accepts("\u{589E}\u{957F}\u{4E86}50%\u{3002}", for: "\u{589E}\u{957F}\u{4E86}\u{767E}\u{5206}\u{4E4B}\u{4E94}\u{5341}") &&
                  !SecondPass.accepts("", for: said) && !SecondPass.accepts("\u{597D}", for: said) &&
                  !SecondPass.accepts(String(repeating: said, count: 4), for: said) &&
                  !SecondPass.accepts(said, for: ""), "length guard")
        let pcm = try audio(1)
        let good = FakePolish(said + "\u{3002}")
        var result = try await dictate(pcm, in: home, polish: good)
        try check(result.text == said + "\u{3002}" && abs(good.bytes - pcm.count) <= 640 && good.ended && !good.canceled,
                  "the second-pass text replaces the streaming text")
        for (reply, name) in [(nil as String?, "no answer"), ("\u{597D}", "an answer that lost the speech")] {
            let fake = FakePolish(reply)
            result = try await dictate(pcm, in: home, polish: fake)
            try check(result.text == said && fake.ended && fake.canceled, name)
        }
        let unused = FakePolish(said + "\u{3002}")
        result = try await dictate(pcm, in: home, polish: unused, wanted: false)
        try check(result.text == said && unused.canceled && !unused.ended, "a canceled dictation")
        print("PASS  second-pass text replaces the streaming text; no answer, a lost answer and a cancel keep it")
    }

    /// The test program plays a recognizer that dies or never answers.
    @MainActor
    static func polishFailures(in home: URL) async throws {
        let weights = home.appendingPathComponent("weights")
        try manager.createDirectory(at: weights, withIntermediateDirectories: true)
        for i in 0..<16 {
            manager.createFile(atPath: weights.appendingPathComponent("1_0_0_0_\(i).metal.weight").path, contents: nil)
        }
        let me = URL(fileURLWithPath: CommandLine.arguments[0])
        let clock = ProcessInfo.processInfo
        let pcm = try audio(1)
        let dying = SecondPassEngine(python: me, script: URL(fileURLWithPath: "--die"), weights: weights, idle: 60)
        guard let lost = dying.begin(hotwords: []) else { throw CheckFailed(description: "start a recognizer") }
        var began = clock.systemUptime
        let result = try await dictate(pcm, in: home, polish: lost)
        try check(try result.text == expected(1) && clock.systemUptime - began < 3 && dying.processIdentifier == nil,
                  "a recognizer that died costs no text and no wait")
        let silent = SecondPassEngine(python: me, script: URL(fileURLWithPath: "--hang"), weights: weights, idle: 60)
        guard let stuck = silent.begin(hotwords: []), let pid = silent.processIdentifier else {
            throw CheckFailed(description: "start a recognizer")
        }
        stuck.append(pcm)
        began = clock.systemUptime
        try check(stuck.result(timeout: 0.4) == nil && clock.systemUptime - began < 1.5, "a stuck recognizer answers nothing")
        try await Task.sleep(nanoseconds: 300_000_000)
        try check(kill(pid, 0) != 0 && silent.processIdentifier == nil, "a stuck recognizer is stopped")
        guard let next = silent.begin(hotwords: []), let second = silent.processIdentifier, second != pid else {
            throw CheckFailed(description: "a new recognizer after a stuck one")
        }
        next.cancel()
        try manager.removeItem(at: weights.appendingPathComponent("1_0_0_0_7.metal.weight"))
        try check(silent.begin(hotwords: []) == nil, "no second pass without its weights")
        print("PASS  a second pass that died, hung or has no weights keeps the streaming text and is replaced")
    }

    /// The real second pass from the built app. Needs its weights on this Mac.
    @MainActor
    static func secondPass(in home: URL) async throws {
        let environment = ProcessInfo.processInfo.environment
        guard let app = environment["VOXT_TEST_APP"], let folder = environment["VOXT_TEST_WEIGHTS"],
              let bundle = Bundle(path: app), SecondPass.installed(at: URL(fileURLWithPath: folder)),
              let service = SecondPassEngine(bundle: bundle, weights: URL(fileURLWithPath: folder), idle: 1) else {
            print("SKIP  second pass: its weights are not on this Mac")
            return
        }
        func letters(_ text: String) -> String { text.filter { $0.isLetter || $0.isNumber } }
        let clock = ProcessInfo.processInfo
        var times: [Int] = []
        for i in 1...3 {
            let began = clock.systemUptime
            guard let session = service.begin(hotwords: []) else { throw CheckFailed(description: "start the second pass") }
            let result = try await dictate(try audio(i), in: home, polish: session)
            times.append(Int((clock.systemUptime - began) * 1000))
            try check(try letters(result.text) == letters(expected(i)) && result.text.hasSuffix("\u{3002}"),
                      "second pass of sample \(i): \(result.text)")
        }
        guard let pid = service.processIdentifier else { throw CheckFailed(description: "the model stays loaded") }
        var input = Data()
        var wanted = ""
        for _ in 0..<10 {
            for i in 1...3 {
                input.append(try audio(i))
                input.append(Data(count: 25_600))
                wanted += try expected(i)
            }
        }
        guard let long = service.begin(hotwords: []) else { throw CheckFailed(description: "start the second pass") }
        let whole = try await dictate(input, in: home, polish: long)
        try check(letters(whole.text) == letters(wanted) && whole.text.filter({ $0 == "\u{3002}" }).count >= 25,
                  "long second pass: \(whole.text.prefix(120))")
        var names = "not tested"
        if let file = environment["VOXT_TEST_NAME_PCM"], let pcm = manager.contents(atPath: file) {
            guard let plain = service.begin(hotwords: []) else { throw CheckFailed(description: "start the second pass") }
            let before = try await dictate(pcm, in: home, polish: plain)
            guard let hinted = service.begin(hotwords: Hotwords.parse("\u{674E}\u{601D}\u{9F50}\u{FF0C}\u{5F20}\u{73CA}\n\u{5E94}\u{8BFA}")) else {
                throw CheckFailed(description: "start the second pass")
            }
            let after = try await dictate(pcm, in: home, polish: hinted)
            try check(before.text.contains("\u{5F20}\u{5C71}") && after.text.contains("\u{5F20}\u{73CA}") && after.text.contains("3\u{70B9}"),
                      "hotword: \(before.text) -> \(after.text)")
            names = "The spelling matched the supplied hotword"
        }
        try await Task.sleep(nanoseconds: 2_500_000_000)
        try check(kill(pid, 0) != 0 && service.processIdentifier == nil, "the idle recognizer leaves")
        guard let again = service.begin(hotwords: []) else { throw CheckFailed(description: "restart the second pass") }
        let result = try await dictate(try audio(2), in: home, polish: again)
        try check(try letters(result.text) == letters(expected(2)) && result.text.hasSuffix("\u{3002}"), "second pass after a restart")
        print("PASS  real second pass: 3 samples with punctuation in \(times) ms (the first loads the model), " +
              "\(Int(whole.duration)) s in sequence, \(names), left after 1 s idle and came back")
    }

    @MainActor
    static func main() async {
        do {
            if CommandLine.arguments.contains(where: { $0.hasSuffix("--die") }) {
                _ = FileHandle.standardInput.readData(ofLength: 5)
                kill(getpid(), SIGKILL)
            }
            if CommandLine.arguments.contains(where: { $0.hasSuffix("--hang") }) {
                sleep(120)
                exit(1)
            }
            if CommandLine.arguments.count == 2, CommandLine.arguments[1] == "--stream" {
                _ = FileHandle.standardInput.readData(ofLength: 4)
                kill(getpid(), SIGKILL)
                exit(1)
            }
            if CommandLine.arguments.count == 4 {
                try crash(in: URL(fileURLWithPath: CommandLine.arguments[3]))
                return
            }
            let root = manager.temporaryDirectory.appendingPathComponent("VoxtTests-\(UUID().uuidString)")
            defer { try? manager.removeItem(at: root) }
            try await liveDictation(in: root.appendingPathComponent("live"), rate: 16_000)
            try await liveDictation(in: root.appendingPathComponent("native"), rate: 48_000)
            try workerFailure(in: root.appendingPathComponent("worker"))
            try await offlineInput(in: root.appendingPathComponent("manual"))
            try await bluetooth(in: root.appendingPathComponent("bluetooth"))
            try checkConversion()
            try segmentation(in: root.appendingPathComponent("segments"))
            try recovery(in: root.appendingPathComponent("recovery"))
            try corruptHistory(in: root.appendingPathComponent("corrupt"))
            try await longRecording(in: root.appendingPathComponent("long"))
            try await polishing(in: root.appendingPathComponent("polish"))
            try await polishFailures(in: root.appendingPathComponent("failures"))
            try await secondPass(in: root.appendingPathComponent("second"))
        } catch {
            FileHandle.standardError.write(Data("FAIL \(error)\n".utf8))
            exit(1)
        }
    }
}
