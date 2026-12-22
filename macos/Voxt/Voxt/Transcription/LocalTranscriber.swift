import AVFoundation
import CoreAudio
import AudioToolbox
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

/// A slow recognition job never stalls the mic or the disk writer. Only sealed
/// file URLs wait on the recognition queue. Stop drains the disk queue first.
final class RecordingStream: @unchecked Sendable {
    private let lock = NSLock()
    private let io = DispatchQueue(label: "VoxtLocal.pcm", qos: .userInitiated)
    private let inference = DispatchQueue(label: "VoxtLocal.asr", qos: .userInitiated)
    private var converter: PCMConverter?
    private var generation = 0
    private let writer: PCMWriter
    private let draft: DictationDraft
    private let level: (Float, Int) -> Void
    private let failure: () -> Void
    private var closed = false
    private var captureFailed = false
    private var writeFailed = false

    init(draft: DictationDraft, engine: SegmentRecognizing,
         level: @escaping (Float, Int) -> Void, preview: @escaping (String) -> Void,
         failure: @escaping () -> Void) {
        self.draft = draft
        self.level = level
        self.failure = failure
        let queue = inference
        writer = PCMWriter(draft: draft) { file in
            queue.async {
                if let text = try? draft.process(file, with: engine), !text.isEmpty {
                    DispatchQueue.main.async { preview(text) }
                }
            }
        }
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

    func finish(_ completion: @escaping (Transcript?, Bool) -> Void) {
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
        inference.async { [draft] in
            let result = try? draft.collect()
            DispatchQueue.main.async { completion(result, interrupted) }
        }
    }
}

/// The hardware queue may block for seconds during Bluetooth profile changes.
/// Never block the main run loop, the Fn event tap or the recording panel on it.
protocol MicrophoneInput: AnyObject {
    func start(device: AudioDeviceID, receive: @escaping @Sendable (AVAudioPCMBuffer) -> Void,
               ready: @escaping (Bool) -> Void)
    func stop()
}

private final class EngineInput: MicrophoneInput, @unchecked Sendable {
    private static let hardware = DispatchQueue(label: "VoxtLocal.input", qos: .userInitiated)
    private let lock = NSLock()
    private var cancelled = false
    private var active: AVAudioEngine? // hardware queue only
    private var stopped: Bool { lock.withLock { cancelled } }

    func start(device: AudioDeviceID, receive: @escaping @Sendable (AVAudioPCMBuffer) -> Void,
               ready: @escaping (Bool) -> Void) {
        Self.hardware.async { [self] in
            guard !stopped else { return }
            do {
                let engine = AVAudioEngine()
                let input = engine.inputNode
                if device != 0 { try applyPreferredInputDevice(device, to: input) }
                let format = input.outputFormat(forBus: 0)
                guard format.sampleRate > 0, format.channelCount > 0 else { throw DictationError.inputDevice }
                guard !stopped else { return }
                if #available(macOS 27, *) {
                    try input.installAudioTap(onBus: 0, bufferSize: 1024, format: nil) { buffer, _ in
                        receive(AVAudioPCMBuffer(copying: buffer))
                    }
                } else {
                    input.installTap(onBus: 0, bufferSize: 1024, format: nil) { buffer, _ in receive(buffer) }
                }
                active = engine
                engine.prepare()
                guard !stopped else { return }
                try engine.start()
                DispatchQueue.main.async { ready(true) }
            } catch {
                DispatchQueue.main.async { ready(false) }
            }
        }
    }

    func stop() {
        lock.withLock { cancelled = true }
        Self.hardware.async { [self] in
            guard let engine = active else { return }
            engine.inputNode.removeTap(onBus: 0)
            engine.stop()
            active = nil
        }
    }

    private func applyPreferredInputDevice(_ preferred: AudioDeviceID, to inputNode: AVAudioInputNode) throws {
        if #available(macOS 27, *) {
            try inputNode.withAudioUnit { unit in try setDevice(preferred, unit: unit) }
        } else {
            try setDevice(preferred, unit: inputNode.audioUnit)
        }
    }

    private func setDevice(_ preferred: AudioDeviceID, unit: AudioUnit?) throws {
        guard let audioUnit = unit else { throw DictationError.inputDevice }
        var deviceID = preferred
        let status = AudioUnitSetProperty(
            audioUnit,
            kAudioOutputUnitProperty_CurrentDevice,
            kAudioUnitScope_Global,
            0,
            &deviceID,
            UInt32(MemoryLayout<AudioDeviceID>.size)
        )
        if status != noErr { throw DictationError.inputDevice }
    }
}

/// A configuration notification alone says nothing about a break in the
/// audio stream. Only recover when frames (including silence) actually stop.
@MainActor
final class LocalTranscriber {
    let draft: DictationDraft
    private let makeInput: () -> MicrophoneInput
    private let recognizer: SegmentRecognizing
    private var stream: RecordingStream?
    private var input: MicrophoneInput?
    private var watchdog: Timer?
    private var device: AudioDeviceID = 0
    private var retries = 0
    private var connectedAt: TimeInterval?
    private var deadline: TimeInterval = 0
    private var interrupted: ((Bool) -> Void)?
    private var connecting: (() -> Void)?
    private var receivedAudio = false
    private var now: TimeInterval { ProcessInfo.processInfo.systemUptime }

    init(draft: DictationDraft, recognizer: SegmentRecognizing = LocalEngine(),
         makeInput: @escaping () -> MicrophoneInput = { EngineInput() }) {
        self.draft = draft
        self.recognizer = recognizer
        self.makeInput = makeInput
    }

    func startRecording(device: AudioDeviceID, level: @escaping (Float, Int) -> Void,
                        preview: @escaping (String) -> Void, connecting: @escaping () -> Void,
                        interrupted: @escaping (Bool) -> Void) {
        guard stream == nil else { return }
        self.device = device
        self.connecting = connecting
        self.interrupted = interrupted
        stream = RecordingStream(draft: draft, engine: recognizer, level: { [weak self] value, seconds in
            guard let self, self.stream != nil, self.input != nil else { return }
            self.receivedAudio = true
            if self.connectedAt == nil { self.connectedAt = self.now }
            self.deadline = self.now + 2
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
        deadline = now + 12
        source.start(device: device, receive: stream.receiver()) { [weak self, weak source] started in
            guard let self, let source, self.input === source else { return }
            guard started else { self.retry(); return }
            if self.connectedAt == nil { self.deadline = self.now + 3 }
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
        deadline = now + [0.15, 0.4, 0.8][retries]
        retries += 1
        connecting?()
    }

    private func fail() {
        watchdog?.invalidate()
        interrupted?(!receivedAudio)
    }

    func stopRecording(_ completion: @escaping (Transcript?, Bool) -> Void) {
        watchdog?.invalidate()
        watchdog = nil
        interrupted = nil
        connecting = nil
        input?.stop()
        input = nil
        guard let stream else { completion(try? draft.collect(), true); return }
        self.stream = nil
        stream.finish(completion)
    }
}
