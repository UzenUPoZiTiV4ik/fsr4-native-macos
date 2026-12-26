import SwiftUI

@MainActor
@Observable
final class NotProtonController {
    let library: NativeLibrary
    init(library: NativeLibrary) { self.library = library }
    var supported = false
    var steamInstalled = false
    var state = NotProtonPlugin.State.absent
    var busy = false
    var error: String?

    var canUninstall: Bool { state == .installed || state == .repair }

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
        steamInstalled = NSWorkspace.shared.urlForApplication(withBundleIdentifier: "com.valvesoftware.steam") != nil ||
            FileManager.default.fileExists(atPath: NativeGames.steam.path)
        supported = version.map(NotProtonPlugin.supportsPlugins) == true || runners.contains { tool in
            let runner = try? String(contentsOf: tool.appendingPathComponent("run"), encoding: .utf8)
            return runner?.contains("NOTPROTON_PLUGIN_LIBS") == true
        }
    }

    @discardableResult
    func play(_ game: NotProtonGame) -> Bool {
        refresh()
        guard supported, state == .installed else { return false }
        guard let url = game.launchURL,
              !NativeGames.notProtonGames(scanForDLSS: false, onlyID: game.id).isEmpty,
              NSWorkspace.shared.open(url) else {
            error = String(localized: "Could not open Steam.")
            library.refresh()
            return false
        }
        error = nil
        return true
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
                if remove {
                    for game in library.notProtonGames {
                        UserDefaults.standard.removeObject(forKey: SteamSetupRoute.notProton.key(game.id))
                    }
                    library.refreshConfirmations()
                }
                refresh()
            } catch let failure {
                refresh()
                error = failure.localizedDescription
            }
        }
    }
}

/// Setup steps for one NotProton game. The launcher installs the plugin itself.
struct NotProtonSection: View {
    static let downloads = URL(string: "https://github.com/NotProtonNot/NotProton/releases")!
    let plugin: NotProtonController
    let game: NotProtonGame

    var body: some View {
        Group {
            if !game.dlssDetected {
                Section {
                    HStack(alignment: .firstTextBaseline, spacing: 10) {
                        Image(systemName: "exclamationmark.triangle.fill").foregroundStyle(.yellow)
                        Text("FSR4Mac didn’t detect DLSS Super Resolution. You can continue setup, but upscaling requires a DLSS option in the game’s graphics settings.")
                            .fixedSize(horizontal: false, vertical: true)
                    }
                }
            }
            if !plugin.supported || plugin.state != .installed {
                Section("NotProton") {
                    if plugin.supported && plugin.state != .conflict {
                        Text("Install the FSR 4 plugin once, then enable it separately for each game in Steam.")
                    }
                    installationControls
                }
            }
            if plugin.supported && plugin.state != .conflict {
                Section("Enable FSR 4 in Steam") {
                    step(1, Text("In your Steam Library, right-click \(game.name) and choose **Properties**."))
                    step(2, Text("Select **Compatibility** and scroll all the way to the bottom."))
                    step(3, Text("Under **FSR4Mac**, turn on **FSR 4**."))
                }
            }
            if plugin.state == .installed && plugin.supported, let error = plugin.error {
                Text(error).foregroundStyle(.red)
            }
        }
    }

    private func step(_ number: Int, _ instruction: Text) -> some View {
        HStack(alignment: .firstTextBaseline, spacing: 10) {
            Image(systemName: "\(number).circle.fill").foregroundStyle(.tint)
            instruction.fixedSize(horizontal: false, vertical: true)
        }
    }

    @ViewBuilder
    private var installationControls: some View {
        if !plugin.supported {
            Text("Install NotProton 1.3 or later to use the plugin.")
            Link("Get NotProton", destination: Self.downloads)
        }
        if plugin.state == .conflict {
            Text("Existing plugin files are unmanaged. No files were changed.")
        } else if plugin.supported {
            HStack {
                if plugin.state == .repair {
                    Text("FSR 4 plugin needs an update")
                } else {
                    Text("FSR 4 plugin")
                }
                Spacer()
                if plugin.busy { ProgressView().controlSize(.small) }
                Button(plugin.state == .absent ? "Install Plugin" : "Update Plugin") { plugin.change() }
                    .disabled(!plugin.library.launch.ready)
            }
            .disabled(plugin.busy)
        }
        if !plugin.library.launch.ready && plugin.state != .installed {
            Text("The native runtime is missing. Rebuild the app with the native package.")
        }
        if let error = plugin.error { Text(error).foregroundStyle(.red) }
    }
}
