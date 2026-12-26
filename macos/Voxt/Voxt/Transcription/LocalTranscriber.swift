import AVFoundation
import Foundation

/// Preserve filter state and fractional positions across buffers of the same format.
final class PCMConverter {
    let converter: AVAudioConverter
    let output: AVAudioFormat

    init(input: AVAudioFormat) throws {
        guard input.channelCount > 0, input.sampleRate > 0,
              let output = AVAudioFormat(commonFormat: .pcmFormatInt16, sampleRate: 16_000,
                                         channels: 1, interleaved: false),
              let converter = AVAudioConverter(from: input, to: output) else {
            throw DictationError.unsupportedAudio
        }
        self.output = output
        self.converter = converter
    }

    func convert(_ input: AVAudioPCMBuffer?) throws -> (Data, Float) {
        let frames = Double(input?.frameLength ?? 0) * 16_000 / converter.inputFormat.sampleRate
        guard let buffer = AVAudioPCMBuffer(pcmFormat: output,
                                            frameCapacity: AVAudioFrameCount(ceil(frames)) + 1024) else {
            throw DictationError.unsupportedAudio
        }
        var offset: AVAudioFrameCount = 0
        var error: NSError?
        let result = converter.convert(to: buffer, error: &error) { requested, status in
            guard let input else { status.pointee = .endOfStream; return nil }
            guard offset < input.frameLength, requested > 0 else { status.pointee = .noDataNow; return nil }
            // A converter can request a large hardware buffer in several pulls.
            // Returning too many frames in a single pull silently loses its tail.
            let count = min(requested, input.frameLength - offset)
            status.pointee = .haveData
            if count == input.frameLength {
                offset += count
                return input
            }
            guard let part = AVAudioPCMBuffer(pcmFormat: input.format, frameCapacity: count) else {
                status.pointee = .noDataNow
                return nil
            }
            part.frameLength = count
            let stride = Int(input.format.streamDescription.pointee.mBytesPerFrame)
            let original = UnsafeMutableAudioBufferListPointer(input.mutableAudioBufferList)
            let slice = UnsafeMutableAudioBufferListPointer(part.mutableAudioBufferList)
            for i in original.indices {
                guard let source = original[i].mData, let target = slice[i].mData else {
                    status.pointee = .noDataNow
                    return nil
                }
                target.copyMemory(from: source.advanced(by: Int(offset) * stride), byteCount: Int(count) * stride)
            }
            offset += count
            return part
        }
        guard result != .error, error == nil, offset == (input?.frameLength ?? 0),
              let channel = buffer.int16ChannelData?[0] else {
            throw DictationError.unsupportedAudio
        }
        let count = Int(buffer.frameLength)
        guard count > 0 else { return (Data(), 0) }
        var rms: Float = 0
        for sample in UnsafeBufferPointer(start: channel, count: count) {
            let value = Float(sample) / 32_768
            rms += value * value
        }
        return (Data(bytes: channel, count: count * 2), min(sqrt(rms / Float(count)) * 20, 1))
    }
}

/// Write and recognize the same incoming samples on separate serial queues.
/// The mic never waits on inference. Stop drains the disk queue first.
/// The second pass hears the same samples and may rewrite the finished text.
final class RecordingStream: @unchecked Sendable {
    private let lock = NSLock()
    private let io = DispatchQueue(label: "VoxtLocal.pcm", qos: .userInitiated)
    private let inference = DispatchQueue(label: "VoxtLocal.asr", qos: .userInitiated)
    private var converter: PCMConverter?
    private var generation = 0
    private let writer: PCMWriter
    private let draft: DictationDraft
    private let polish: PolishSession?
    private let level: (Float, Int) -> Void
    private let failure: () -> Void
    private var closed = false
    private var captureFailed = false
    private var writeFailed = false

    init(draft: DictationDraft, engine: SegmentRecognizing, polish: PolishSession? = nil,
         level: @escaping (Float, Int) -> Void, preview: @escaping (String) -> Void,
         failure: @escaping () -> Void) {
        self.draft = draft
        self.polish = polish
        self.level = level
        self.failure = failure
        let queue = inference
        let session = StreamingTranscript(draft: draft, engine: engine, preview: preview)
        queue.async { session.prepare() }
        writer = PCMWriter(draft: draft, samplesReady: { pcm in
            queue.async { session.append(pcm) }
            polish?.append(pcm)
        }, sealed: { file in
            queue.async { session.seal(file) }
        })
    }

    /// Fence off late callbacks from a previous input before a reconnect.
    func receiver() -> @Sendable (AVAudioPCMBuffer) -> Void {
        let token = lock.withLock {
            generation += 1
            return generation
        }
        return { [weak self] buffer in self?.accept(buffer, token: token) }
    }

    func detachReceiver() {
        lock.withLock { generation += 1 }
    }

    private func accept(_ buffer: AVAudioPCMBuffer, token: Int) {
        lock.lock()
        defer { lock.unlock() }
        guard !closed, !captureFailed, token == generation, buffer.frameLength > 0 else { return }
        do {
            // Use the actual buffer format. Switching a Bluetooth profile can
            // change it after the engine has started. Keep the same PCM writer.
            if converter?.converter.inputFormat != buffer.format {
                let next = try PCMConverter(input: buffer.format)
                if let converter {
                    let tail = try converter.convert(nil).0
                    if !tail.isEmpty { io.async { [self] in write(tail, 0) } }
                }
                converter = next
            }
            guard let converter else { return }
            let (data, value) = try converter.convert(buffer)
            if !data.isEmpty {
                io.async { [self] in write(data, value) }
            }
        } catch {
            captureFailed = true
            DispatchQueue.main.async { [failure] in failure() }
        }
    }

    private func write(_ data: Data, _ value: Float) {
        guard !writeFailed else { return }
        do {
            try writer.append(data)
            let seconds = writer.total / 16_000
            DispatchQueue.main.async { [level] in level(value, seconds) }
        } catch {
            writeFailed = true
            DispatchQueue.main.async { [failure] in failure() }
        }
    }

    /// How long the end of a dictation waits for the second pass. One
    /// segment of at most 18.5 s remains by then, and it takes about a second.
    static let polishWait: TimeInterval = 6

    func finish(polish wanted: Bool = true, _ completion: @escaping (Transcript?, Bool) -> Void) {
        lock.lock()
        guard !closed else { lock.unlock(); return }
        closed = true
        let tail = try? converter?.convert(nil).0
        let streamFailed = captureFailed || (converter != nil && tail == nil)
        lock.unlock()
        let interrupted = io.sync {
            if let tail, !tail.isEmpty { write(tail, 0) }
            do { try writer.seal() } catch { writeFailed = true }
            return writeFailed || streamFailed
        }
        // Both recognizers finish the same audio at the same time.
        if wanted && !interrupted { polish?.end() } else { polish?.cancel() }
        inference.async { [draft, polish] in
            var result = try? draft.collect()
            if wanted, !interrupted, let streaming = result, streaming.missing == 0, !streaming.text.isEmpty,
               let text = polish?.result(timeout: Self.polishWait), SecondPass.accepts(text, for: streaming.text) {
                result = streaming.with(text: text)
            } else {
                polish?.cancel()
            }
            DispatchQueue.main.async { completion(result, interrupted) }
        }
    }
}

/// The hardware queue may block for seconds during Bluetooth profile changes.
/// Never block the main run loop, the Fn event tap or the recording panel on it.
protocol MicrophoneInput: AnyObject {
    func start(device: String, receive: @escaping @Sendable (AVAudioPCMBuffer) -> Void,
               ready: @escaping (Bool) -> Void)
    func stop()
}

/// A configuration notification alone says nothing about a break in the
/// audio stream. Only recover when frames (including silence) actually stop.
@MainActor
final class LocalTranscriber {
    let draft: DictationDraft
    private let makeInput: () -> MicrophoneInput
    private let recognizer: SegmentRecognizing
    private let polish: PolishSession?
    private var stream: RecordingStream?
    private var input: MicrophoneInput?
    private var watchdog: Timer?
    private var device = ""
    private var retries = 0
    private var connectedAt: TimeInterval?
    private var deadline: TimeInterval = 0
    private var interrupted: ((Bool) -> Void)?
    private var connecting: (() -> Void)?
    private var receivedAudio = false
    private var now: TimeInterval { ProcessInfo.processInfo.systemUptime }

    init(draft: DictationDraft, recognizer: SegmentRecognizing = LocalEngine(), polish: PolishSession? = nil,
         makeInput: @escaping () -> MicrophoneInput = { QueueMicrophone() }) {
        self.draft = draft
        self.recognizer = recognizer
        self.polish = polish
        self.makeInput = makeInput
    }

    func startRecording(device: String, level: @escaping (Float, Int) -> Void,
                        preview: @escaping (String) -> Void, connecting: @escaping () -> Void,
                        interrupted: @escaping (Bool) -> Void) {
        guard stream == nil else { return }
        self.device = device
        self.connecting = connecting
        self.interrupted = interrupted
        stream = RecordingStream(draft: draft, engine: recognizer, polish: polish, level: { [weak self] value, seconds in
            guard let self, self.stream != nil, self.input != nil else { return }
            self.receivedAudio = true
            if self.connectedAt == nil { self.connectedAt = self.now }
            self.deadline = self.now + 1
            if let start = self.connectedAt, self.now - start > 4 { self.retries = 0 }
            level(value, seconds)
        }, preview: preview, failure: { [weak self] in self?.fail() })
        connecting()
        let timer = Timer(timeInterval: 0.25, repeats: true) { [weak self] _ in
            MainActor.assumeIsolated { self?.checkInput() }
        }
        watchdog = timer
        RunLoop.main.add(timer, forMode: .common)
        connect()
    }

    private func connect() {
        guard let stream else { return }
        let source = makeInput()
        input = source
        connectedAt = nil
        deadline = now + 5
        source.start(device: device, receive: stream.receiver()) { [weak self, weak source] started in
            guard let self, let source, self.input === source else { return }
            guard started else { self.retry(); return }
            if self.connectedAt == nil { self.deadline = self.now + 1.25 }
        }
    }

    func checkInput(at time: TimeInterval? = nil) {
        guard stream != nil, (time ?? now) >= deadline else { return }
        if input == nil { connect() } else { retry() }
    }

    private func retry() {
        stream?.detachReceiver()
        input?.stop()
        input = nil
        guard retries < 3 else { fail(); return }
        deadline = now + [0.10, 0.25, 0.5][retries]
        retries += 1
        connecting?()
    }

    private func fail() {
        watchdog?.invalidate()
        interrupted?(!receivedAudio)
    }

    /// `polish: false` keeps the streaming text: a canceled or interrupted
    /// dictation goes to the history only and nobody waits for it.
    func stopRecording(polish wanted: Bool = true, _ completion: @escaping (Transcript?, Bool) -> Void) {
        watchdog?.invalidate()
        watchdog = nil
        interrupted = nil
        connecting = nil
        input?.stop()
        input = nil
        guard let stream else {
            polish?.cancel()
            completion(try? draft.collect(), true)
            return
        }
        self.stream = nil
        stream.finish(polish: wanted, completion)
    }
}
