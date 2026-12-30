import Foundation

/// TinyASR in its own process (asr-tiny), with the same events as asr-live.
/// It finds the sentences by itself and reads each one again before it is
/// final, so the second pass has no part in it. One language per process.
/// The application contains its models.
struct TinyEngine: SegmentRecognizing {
    let model: String
    let language: String
    var hotwords: [String] = []
    var executable = Bundle.main.bundleURL.appendingPathComponent("Contents/Helpers/asr-tiny")
    var models = Bundle.main.bundleURL.appendingPathComponent("Contents/Resources/Models", isDirectory: true)

    private var arguments: [String] {
        ["--model", model, "--language", language] + hotwords.flatMap { ["--hotword", $0] }
    }

    func installed() -> Bool {
        let folder = models.appendingPathComponent("tinyasr", isDirectory: true)
        return [model, "silero_vad.onnx"].allSatisfy {
            FileManager.default.fileExists(atPath: folder.appendingPathComponent($0).path)
        } && FileManager.default.isExecutableFile(atPath: executable.path)
    }

    func openStream(text: @escaping (String) -> Void) throws -> LiveRecognizing? {
        try LocalSpeechStream(executable: executable, arguments: arguments, models: models, text: text)
    }

    func recognize(_ pcm: URL) throws -> String {
        try SavedAudio.recognize(pcm, with: executable, arguments: arguments + ["--text"], models: models)
    }
}
