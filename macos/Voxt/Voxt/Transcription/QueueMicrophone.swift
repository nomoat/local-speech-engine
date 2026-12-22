import AudioToolbox
import AVFoundation
import Foundation
import OSLog

/// Record only the chosen input. A duplex engine also opens the default
/// output, which can trigger a Bluetooth profile switch on every start.
final class QueueMicrophone: MicrophoneInput, @unchecked Sendable {
    private static let hardware = DispatchQueue(label: "VoxtLocal.input", qos: .userInitiated)
    private static let delivery = DispatchQueue(label: "VoxtLocal.samples", qos: .userInitiated)
    private let lock = NSLock()
    private var cancelled = false
    private var active: AudioQueueRef? // hardware queue only
    private var stopped: Bool { lock.withLock { cancelled } }
    private let timing = Logger(subsystem: "com.nomoat.VoxtLocal", category: "latency")

    static func bufferBytes(rate: Double) -> UInt32 { UInt32((rate / 50).rounded()) * 2 }

    func start(device: String, receive: @escaping @Sendable (AVAudioPCMBuffer) -> Void,
               ready: @escaping (Bool) -> Void) {
        Self.hardware.async { [self] in
            guard !stopped else { return }
            do {
                try open(device, receive: receive)
                DispatchQueue.main.async { ready(true) }
            } catch {
                dispose()
                DispatchQueue.main.async { ready(false) }
            }
        }
    }

    private func open(_ uid: String, receive: @escaping @Sendable (AVAudioPCMBuffer) -> Void) throws {
        // Follow the selected input even when the system default is a headset.
        // PCMConverter resamples its native rate to the engine's 16 kHz.
        guard let rate = AudioInputDeviceManager.nominalRate(uid: uid) else { throw DictationError.inputDevice }
        var description = AudioStreamBasicDescription(
            mSampleRate: rate, mFormatID: kAudioFormatLinearPCM,
            mFormatFlags: kLinearPCMFormatFlagIsSignedInteger | kAudioFormatFlagIsPacked,
            mBytesPerPacket: 2, mFramesPerPacket: 1, mBytesPerFrame: 2,
            mChannelsPerFrame: 1, mBitsPerChannel: 16, mReserved: 0
        )
        guard let format = AVAudioFormat(commonFormat: .pcmFormatInt16, sampleRate: rate,
                                         channels: 1, interleaved: false) else {
            throw DictationError.unsupportedAudio
        }
        var queue: AudioQueueRef?
        let status = AudioQueueNewInputWithDispatchQueue(&queue, &description, 0, Self.delivery) {
            [weak self] queue, block, _, _, _ in
            guard let self, !self.stopped else { return }
            let bytes = block.pointee.mAudioDataByteSize
            if bytes > 0, bytes <= block.pointee.mAudioDataBytesCapacity, bytes.isMultiple(of: 2),
               let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: bytes / 2),
               let samples = buffer.int16ChannelData?[0] {
                buffer.frameLength = bytes / 2
                memcpy(samples, block.pointee.mAudioData, Int(bytes))
                receive(buffer)
            }
            if !self.stopped { AudioQueueEnqueueBuffer(queue, block, 0, nil) }
        }
        guard status == noErr, let queue else { throw DictationError.inputDevice }
        active = queue
        if !uid.isEmpty {
            let name = uid as CFString
            var reference = Unmanaged.passUnretained(name)
            let selection = withExtendedLifetime(name) {
                AudioQueueSetProperty(queue, kAudioQueueProperty_CurrentDevice, &reference,
                                      UInt32(MemoryLayout<CFString>.size))
            }
            guard selection == noErr else { throw DictationError.inputDevice }
        }
        for _ in 0..<6 {
            var buffer: AudioQueueBufferRef?
            guard AudioQueueAllocateBuffer(queue, Self.bufferBytes(rate: rate), &buffer) == noErr, let buffer,
                  AudioQueueEnqueueBuffer(queue, buffer, 0, nil) == noErr else {
                throw DictationError.inputDevice
            }
        }
        guard !stopped else { throw DictationError.inputDevice }
        let result = AudioQueueStart(queue, nil)
        timing.notice("queue_rate=\(Int(rate), privacy: .public) start_status=\(result, privacy: .public)")
        guard result == noErr else { throw DictationError.inputDevice }
    }

    func stop() {
        lock.withLock { cancelled = true }
        Self.hardware.async { [self] in dispose() }
    }

    private func dispose() {
        guard let queue = active else { return }
        active = nil
        AudioQueueStop(queue, true)
        AudioQueueDispose(queue, true)
    }
}
