import SwiftUI
import Combine

enum SettingsTab: String, CaseIterable, Identifiable {
    case general
    case polish
    case history
    case hotkey
    case about

    var id: String { rawValue }

    var title: String {
        switch self {
        case .general: return String(localized: "General")
        case .polish: return String(localized: "Second Pass")
        case .history: return String(localized: "History")
        case .hotkey: return String(localized: "Shortcut")
        case .about: return String(localized: "About")
        }
    }

    var iconName: String {
        switch self {
        case .general: return "slider.horizontal.3"
        case .polish: return "text.badge.checkmark"
        case .history: return "clock.arrow.circlepath"
        case .hotkey: return "keyboard"
        case .about: return "info.circle"
        }
    }
}

@MainActor
final class SettingsNavigation: ObservableObject {
    @Published var tab: SettingsTab = .general
}
