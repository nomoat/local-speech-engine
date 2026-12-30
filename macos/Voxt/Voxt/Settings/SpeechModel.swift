import Foundation

/// The recognizers to choose from. The choice applies from the next dictation.
enum SpeechModel: String, CaseIterable, Identifiable {
    case standard
    case tinyChinese
    case tinyEnglish

    var id: String { rawValue }

    var title: String {
        switch self {
        case .standard: return String(localized: "Doubao (Mandarin)")
        case .tinyChinese: return String(localized: "TinyASR Chinese")
        case .tinyEnglish: return String(localized: "TinyASR English")
        }
    }

    var summary: String {
        switch self {
        case .standard:
            return String(localized: "Live text, then the second pass corrects each sentence.")
        case .tinyChinese:
            return String(localized: "Telegram's small model. Live text in simplified Chinese with its own voice detection and sentence review. English words inside a sentence can come out wrong.")
        case .tinyEnglish:
            return String(localized: "Telegram's small model. Live text in English with its own voice detection and sentence review. It does not write Chinese.")
        }
    }

    /// The two sides of the language button.
    var english: Bool { self == .tinyEnglish }

    private var tiny: TinyEngine? {
        switch self {
        case .standard: return nil
        case .tinyChinese: return TinyEngine(model: "zh.tzf", language: "zh-Hans")
        case .tinyEnglish: return TinyEngine(model: "en-ru-uk.tzf", language: "en")
        }
    }

    var installed: Bool { tiny?.installed() ?? LocalEngine.installed() }

    private static var stored: SpeechModel? {
        UserDefaults.standard.string(forKey: AppPreferenceKey.speechModel).flatMap(SpeechModel.init)
    }

    /// The stored choice. A model whose files are gone gives way to one that is here.
    static var selected: SpeechModel {
        if let stored, stored.installed { return stored }
        return SpeechModel.standard.installed ? .standard : .tinyChinese
    }

    /// A new user picks the language. The app never guesses it.
    static var needsChoice: Bool { stored == nil && !SpeechModel.standard.installed }

    /// Keep the choice. The Chinese side of the language button remembers its model.
    func choose() {
        UserDefaults.standard.set(rawValue, forKey: AppPreferenceKey.speechModel)
        if !english { UserDefaults.standard.set(rawValue, forKey: AppPreferenceKey.chineseModel) }
    }

    /// The model behind one side of the language button.
    static func model(english: Bool) -> SpeechModel {
        if english { return .tinyEnglish }
        if !selected.english { return selected }
        let last = UserDefaults.standard.string(forKey: AppPreferenceKey.chineseModel).flatMap(SpeechModel.init)
        if let last, !last.english, last.installed { return last }
        return SpeechModel.standard.installed ? .standard : .tinyChinese
    }

    /// The recognizer of the next dictation, with the user's settings.
    func recognizer() -> SegmentRecognizing {
        let settings = UserDefaults.standard
        let hotwords = Hotwords.parse(settings.string(forKey: AppPreferenceKey.hotwords) ?? "")
        if var tiny {
            tiny.hotwords = hotwords
            return tiny
        }
        var engine = LocalEngine()
        if settings.bool(forKey: AppPreferenceKey.secondPass), SecondPass.installed() {
            engine.weights = SecondPass.weights
            engine.hotwords = hotwords
        }
        return engine
    }
}
