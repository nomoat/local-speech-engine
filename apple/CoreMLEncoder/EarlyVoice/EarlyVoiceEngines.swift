import Foundation
import LocalSpeechTrial

/// Connects the experiment to Impo's own protocols, so that its unchanged
/// LocalSpeechPipeline can use it. Keep one for the app.
final class EarlyVoice: @unchecked Sendable {
    private let handle: OpaquePointer

    init(directory: URL) throws {
        var status = LST_OK
        var file: Int32 = -1
        guard let handle = lstx_open(directory.path(percentEncoded: false), &status, &file) else {
            throw status == LST_NO_MEMORY ? LocalSpeechEngineError.memory : status == LST_UNSUPPORTED_CPU ? .unsupported : .failed
        }
        self.handle = handle
    }
    deinit { lstx_close(handle) }

    /// For one recording. Release the engines of the last one first.
    func engines() throws -> LocalSpeechEngines {
        guard let detector = lst_detector_open(lstx_model(handle)) else { throw LocalSpeechEngineError.memory }
        let voice = EarlyVoiceDetector(detector)
        guard let recognizer = lstx_recognizer_open(handle) else { throw LocalSpeechEngineError.failed }
        return LocalSpeechEngines(detector: voice, recognizer: EarlyVoiceRecognizer(recognizer))
    }

    func allow(_ allowed: Bool) { lstx_allow(handle, allowed) }
    func unload() { lstx_unload(handle) }
    /// Absolute paths. As text, because a URL would complete a relative one.
    func prepare(supplement: String, sha256: String, cache: String) -> LSTXStart {
        lstx_prepare(handle, supplement, sha256, cache)
    }
    var status: [String: Any] {
        guard let text = lstx_copy_status(handle) else { return [:] }
        defer { free(text) }
        return (try? JSONSerialization.jsonObject(with: Data(bytes: text, count: strlen(text))) as? [String: Any]) ?? [:]
    }
}

private final class EarlyVoiceDetector: LocalVoiceDetecting, @unchecked Sendable {
    private let handle: OpaquePointer
    init(_ handle: OpaquePointer) { self.handle = handle }
    deinit { lst_detector_close(handle) }

    func probabilities(_ samples: [Int16]) throws -> [Float] {
        var scores = [Float](repeating: 0, count: samples.count / LocalSpeechSegmenter.hop + 2)
        let count = lst_detector_push(handle, samples, samples.count, &scores, scores.count)
        guard count >= 0 else { throw LocalSpeechEngineError.failed }
        return Array(scores.prefix(Int(count)))
    }
}

private final class EarlyVoiceRecognizer: LocalWordRecognizing, @unchecked Sendable {
    private let handle: OpaquePointer
    init(_ handle: OpaquePointer) { self.handle = handle }
    deinit { lst_recognizer_close(handle) }

    func push(_ samples: [Int16]) throws -> String {
        let settled = lst_recognizer_needs_boundary(handle) ? try finish() : ""
        guard let text = lst_recognizer_push(handle, samples, samples.count) else { throw LocalSpeechEngineError.failed }
        return settled + String(cString: text)
    }

    func finish() throws -> String {
        guard let text = lst_recognizer_finish(handle) else { throw LocalSpeechEngineError.failed }
        return String(cString: text)
    }
}
