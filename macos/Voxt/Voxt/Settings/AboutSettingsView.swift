import SwiftUI

struct AboutSettingsView: View {
    var body: some View {
        VStack(alignment: .leading, spacing: 18) {
            HStack(spacing: 14) {
                Image(nsImage: NSApp.applicationIconImage)
                    .resizable().frame(width: 72, height: 72)
                VStack(alignment: .leading, spacing: 5) {
                    Text("Voxt Local").font(.title.weight(.semibold))
                    Text("Based on Voxt 1.0.0 · MIT License").foregroundStyle(.secondary)
                }
            }
            GroupBox {
                VStack(alignment: .leading, spacing: 12) {
                    Label("On-device Mandarin dictation", systemImage: "waveform")
                        .font(.headline)
                    Grid(alignment: .leading, horizontalSpacing: 24, verticalSpacing: 10) {
                        GridRow { Text("Engine").foregroundStyle(.secondary); Text("C++ / Accelerate") }
                        GridRow { Text("Model").foregroundStyle(.secondary); Text("5 bundled shards · 320 MiB") }
                        GridRow { Text("Device").foregroundStyle(.secondary); Text("Local CPU") }
                        GridRow { Text("Network").foregroundStyle(.secondary); Text("Disabled") }
                    }
                    Divider()
                    Text("Voxt stores audio in segments on this Mac and deletes it after saving the transcript to History. If Voxt quits early, it recovers the recording on the next launch.")
                        .font(.callout).foregroundStyle(.secondary)
                    Button("Show Local Data in Finder") {
                        NSWorkspace.shared.open(LocalStorage.home)
                    }
                }
                .padding(8)
            }
            Text("Voxt © 2026 Fayaz Ahmed. See Resources/Voxt-LICENSE.txt in the app for the full license.")
                .font(.caption).foregroundStyle(.secondary)
        }
    }
}
