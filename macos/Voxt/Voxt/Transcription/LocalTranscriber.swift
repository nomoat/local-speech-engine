import AVFoundation
import CoreAudio
import AudioToolbox
import Foundation

/// The audio engine delivers hardware-format buffers. Keep one converter per
/// recording so filters and fractional sample positions survive buffer boundaries.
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
        var provided = false
        var error: NSError?
        let result = converter.convert(to: buffer, error: &error) { _, status in
            guard let input else { status.pointee = .endOfStream; return nil }
            guard !provided else { status.pointee = .noDataNow; return nil }
            provided = true
            status.pointee = .haveData
            return input
        }
        guard result != .error, error == nil, let channel = buffer.int16ChannelData?[0] else {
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
    private let converter: PCMConverter
    private let writer: PCMWriter
    private let draft: DictationDraft
    private let level: (Float, Int) -> Void
    private let failure: () -> Void
    private var closed = false
    private var captureFailed = false
    private var writeFailed = false

    init(input: AVAudioFormat, draft: DictationDraft, engine: SegmentRecognizing,
         level: @escaping (Float, Int) -> Void, preview: @escaping (String) -> Void,
         failure: @escaping () -> Void) throws {
        self.converter = try PCMConverter(input: input)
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

    func accept(_ buffer: AVAudioPCMBuffer) {
        lock.lock()
        defer { lock.unlock() }
        guard !closed, !captureFailed else { return }
        do {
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
        let tail = try? converter.convert(nil).0
        let streamFailed = captureFailed || tail == nil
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

@MainActor
final class LocalTranscriber {
    private let audioEngine = AVAudioEngine()
    private var stream: RecordingStream?
    private var observer: NSObjectProtocol?
    private var watchdog: Timer?
    private var lastFrame = ProcessInfo.processInfo.systemUptime
    let draft: DictationDraft

    init(draft: DictationDraft) { self.draft = draft }

    func startRecording(device: AudioDeviceID, level: @escaping (Float, Int) -> Void,
                        preview: @escaping (String) -> Void, interrupted: @escaping () -> Void) throws {
        guard stream == nil else { return }
        let inputNode = audioEngine.inputNode
        if device != 0 { try applyPreferredInputDevice(device, to: inputNode) }
        let format = inputNode.outputFormat(forBus: 0)
        let capture = try RecordingStream(input: format, draft: draft, engine: LocalEngine(),
                                          level: { [weak self] value, seconds in
            self?.lastFrame = ProcessInfo.processInfo.systemUptime
            level(value, seconds)
        }, preview: preview, failure: interrupted)
        if #available(macOS 27, *) {
            try inputNode.installAudioTap(onBus: 0, bufferSize: 1024, format: format) { buffer, _ in
                capture.accept(AVAudioPCMBuffer(copying: buffer))
            }
        } else {
            inputNode.installTap(onBus: 0, bufferSize: 1024, format: format) { buffer, _ in
                capture.accept(buffer)
            }
        }
        stream = capture
        audioEngine.prepare()
        try audioEngine.start()
        lastFrame = ProcessInfo.processInfo.systemUptime
        observer = NotificationCenter.default.addObserver(
            forName: .AVAudioEngineConfigurationChange, object: audioEngine, queue: .main
        ) { _ in interrupted() }
        watchdog = Timer.scheduledTimer(withTimeInterval: 1, repeats: true) { [weak self] _ in
            MainActor.assumeIsolated {
                guard let self, self.stream != nil else { return }
                if !self.audioEngine.isRunning || ProcessInfo.processInfo.systemUptime - self.lastFrame > 5 {
                    interrupted()
                }
            }
        }
    }

    func stopRecording(_ completion: @escaping (Transcript?, Bool) -> Void) {
        if let observer { NotificationCenter.default.removeObserver(observer) }
        observer = nil
        watchdog?.invalidate()
        watchdog = nil
        guard let stream else { completion(try? draft.collect(), true); return }
        self.stream = nil
        audioEngine.inputNode.removeTap(onBus: 0)
        audioEngine.stop()
        stream.finish(completion)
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
