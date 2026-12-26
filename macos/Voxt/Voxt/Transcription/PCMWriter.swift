import Foundation

/// One serial owner. Write all PCM immediately and check energy in 20 ms windows.
/// Prefer quiet boundaries. Even uninterrupted speech fits the engine's input limit.
final class PCMWriter {
    static let maximumSamples = 20 * 16_000
    private let draft: DictationDraft
    private let samplesReady: (Data) -> Void
    private let sealed: (URL) -> Void
    private var file: FileHandle?
    private var index = 0
    private var count = 0
    private var sinceSync = 0
    private var quiet = 0
    private var voiced = false
    private var energy: Int64 = 0
    private var frames = 0
    private(set) var total = 0
    /// Of the whole dictation: the sum of the squared samples and the largest one.
    private(set) var power: Double = 0
    private(set) var peak: Int32 = 0

    init(draft: DictationDraft, samplesReady: @escaping (Data) -> Void = { _ in },
         sealed: @escaping (URL) -> Void) {
        self.draft = draft
        self.samplesReady = samplesReady
        self.sealed = sealed
    }

    func append(_ data: Data) throws {
        guard data.count.isMultiple(of: 2) else { throw DictationError.unsupportedAudio }
        try data.withUnsafeBytes { raw in
            let samples = raw.bindMemory(to: Int16.self)
            var start = 0
            for (i, value) in samples.enumerated() {
                count += 1
                frames += 1
                energy += Int64(value) * Int64(value)
                power += Double(value) * Double(value)
                peak = max(peak, abs(Int32(value)))
                guard frames == 320 else { continue }
                if energy >= 320 * 180 * 180 {
                    quiet = 0
                    voiced = true
                } else {
                    quiet += 320
                }
                frames = 0
                energy = 0
                let pause = count >= 16_000 && voiced && quiet >= (count >= 240_000 ? 3_200 : 9_600)
                if pause || count >= Self.maximumSamples {
                    try write(data, samples: start..<(i + 1))
                    try seal()
                    start = i + 1
                }
            }
            try write(data, samples: start..<samples.count)
        }
        total += data.count / 2
    }

    private func write(_ data: Data, samples: Range<Int>) throws {
        guard !samples.isEmpty else { return }
        if file == nil {
            let url = draft.file(index)
            guard FileManager.default.createFile(atPath: url.path, contents: nil,
                                                 attributes: [.posixPermissions: 0o600]) else {
                throw DictationError.storage
            }
            file = try FileHandle(forWritingTo: url)
        }
        let base = data.startIndex
        let block = data[(base + samples.lowerBound * 2)..<(base + samples.upperBound * 2)]
        try file?.write(contentsOf: block)
        samplesReady(block)
        sinceSync += samples.count
        if sinceSync >= 16_000 {
            try file?.synchronize()
            sinceSync = 0
        }
    }

    func seal() throws {
        guard let file else { return }
        try file.synchronize()
        try file.close()
        self.file = nil
        sealed(draft.file(index))
        index += 1
        count = 0
        sinceSync = 0
        quiet = 0
        voiced = false
        frames = 0
        energy = 0
    }
}
