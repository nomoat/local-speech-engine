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

    @MainActor
    static func longRecording(in home: URL) async throws {
        let draft = try DictationDraft.start(in: home)
        let format = AVAudioFormat(commonFormat: .pcmFormatInt16, sampleRate: 16_000, channels: 1, interleaved: false)!
        var failed = false
        var previews = 0
        let stream = try RecordingStream(input: format, draft: draft, engine: engine,
                                         level: { _, _ in }, preview: { _ in previews += 1 },
                                         failure: { failed = true })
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
            stream.accept(buffer)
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
        try check(body == reference && previews == 30, "long transcription (\(previews) chunks): \(body.prefix(120))")
        let history = TranscriptionHistoryStore(home: home)
        try history.commit(result, draft: draft, interrupted: false)
        try check(history.entries.first?.text == result.text, "long history")
        print("PASS  \(result.duration) seconds, \(previews) phrases, all \(body.count) Chinese characters in sequence")
    }

    @MainActor
    static func main() async {
        do {
            if CommandLine.arguments.count == 4 {
                try crash(in: URL(fileURLWithPath: CommandLine.arguments[3]))
                return
            }
            let root = manager.temporaryDirectory.appendingPathComponent("VoxtTests-\(UUID().uuidString)")
            defer { try? manager.removeItem(at: root) }
            try checkConversion()
            try segmentation(in: root.appendingPathComponent("segments"))
            try recovery(in: root.appendingPathComponent("recovery"))
            try corruptHistory(in: root.appendingPathComponent("corrupt"))
            try await longRecording(in: root.appendingPathComponent("long"))
        } catch {
            FileHandle.standardError.write(Data("FAIL \(error)\n".utf8))
            exit(1)
        }
    }
}
