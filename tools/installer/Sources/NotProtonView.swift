import SwiftUI

@MainActor
@Observable
final class NotProtonController {
    let library: NativeLibrary
    init(library: NativeLibrary) { self.library = library }
    var detected = true
    var supported = false
    var state = NotProtonPlugin.State.absent
    var busy = false
    var error: String?

    private var plugin: NotProtonPlugin {
        NotProtonPlugin(home: FileManager.default.homeDirectoryForCurrentUser, launch: library.launch)
    }

    func refresh() {
        let current = plugin.state
        state = current
        let url = NSWorkspace.shared.urlForApplication(withBundleIdentifier: "com.notproton.NotProton")
        let version = url.flatMap { Bundle(url: $0)?.object(forInfoDictionaryKey: "CFBundleShortVersionString") as? String }
        let tools = NativeGames.steam.deletingLastPathComponent().appendingPathComponent("compatibilitytools.d")
        let entries = (try? FileManager.default.contentsOfDirectory(at: tools, includingPropertiesForKeys: nil)) ?? []
        let runners = entries.filter { NativeGames.isNotProtonTool($0.lastPathComponent) }
        detected = url != nil || !runners.isEmpty ||
            NSWorkspace.shared.urlForApplication(withBundleIdentifier: "com.bridgeplay.Bridgeplay") != nil
        // The alternate app has independent version numbers. Check runner support directly.
        supported = version.map(NotProtonPlugin.supportsPlugins) == true || runners.contains { tool in
            let runner = try? String(contentsOf: tool.appendingPathComponent("run"), encoding: .utf8)
            return runner?.contains("NOTPROTON_PLUGIN_LIBS") == true
        }
    }

    func play(_ game: NotProtonGame) {
        guard let url = game.launchURL, NativeGames.notProtonGames().contains(where: { $0.id == game.id }),
              NSWorkspace.shared.open(url) else {
            error = String(localized: "Could not open Steam.")
            library.refresh()
            return
        }
        error = nil
    }

    func change(remove: Bool = false) {
        guard !busy else { return }
        let installer = plugin
        busy = true
        error = nil
        Task {
            defer { busy = false }
            do {
                try await Task.detached(priority: .userInitiated) {
                    if remove { try installer.remove() } else { try installer.install() }
                }.value
                refresh()
            } catch let failure {
                refresh()
                error = failure.localizedDescription
            }
        }
    }
}

struct NotProtonSection: View {
    let plugin: NotProtonController
    var game: NotProtonGame? = nil

    private var showSection: Bool {
        game != nil || plugin.state == .installed ||
            (plugin.library.notProtonGames.isEmpty && (plugin.detected || plugin.state != .absent))
    }

    var body: some View {
        Group {
            if showSection {
                Section("NotProton") {
                    if let game, plugin.supported, plugin.state != .conflict {
                        Text("After installation, enable FSR 4 in Steam → Properties → Compatibility for \(game.name), then launch the game.")
                    }
                    if !plugin.supported {
                        Text("Install NotProton 1.3 or later to use the plugin.")
                        Link("Get NotProton", destination: URL(string: "https://github.com/NotProtonNot/NotProton/releases")!)
                    }
                    if plugin.state == .conflict {
                        Text("Existing plugin files are unmanaged. No files were changed.")
                    } else {
                        if plugin.supported || plugin.state != .absent {
                            HStack {
                                if plugin.state == .installed {
                                    Text("FSR 4 plugin installed")
                                } else {
                                    Text("FSR 4 plugin")
                                }
                                Spacer()
                                if plugin.supported && (game == nil || plugin.state != .installed) {
                                    Button(plugin.state == .absent ? "Install Plugin" : "Update Plugin") { plugin.change() }
                                        .disabled(!plugin.library.launch.ready)
                                }
                                if plugin.state != .absent {
                                    Button("Uninstall", role: .destructive) { plugin.change(remove: true) }
                                }
                                if plugin.busy { ProgressView().controlSize(.small) }
                            }
                        }
                        if game == nil && plugin.supported {
                            Text("Turn FSR 4 on or off per game in Steam → Properties → Compatibility. Installation alone leaves it off.")
                                .font(.caption).foregroundStyle(.secondary)
                        }
                    }
                    if !plugin.library.launch.ready && plugin.state != .installed {
                        Text("The native runtime is missing. Rebuild the app with the native package.")
                    }
                    if let game, plugin.supported, plugin.state == .absent {
                        Button("Launch Without Plugin") { plugin.play(game) }
                    }
                    if let error = plugin.error { Text(error).foregroundStyle(.red) }
                }
                .disabled(plugin.busy)
            }
        }
    }
}
