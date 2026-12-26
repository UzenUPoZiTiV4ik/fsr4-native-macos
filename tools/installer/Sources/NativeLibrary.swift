import AppKit
import Observation

@MainActor
@Observable
final class NativeLibrary {
    private(set) var games: [NativeGame] = []
    private(set) var notProtonGames: [NotProtonGame] = []
    private(set) var folders = UserDefaults.standard.stringArray(forKey: NativeGames.folderKey) ?? []
    var scanning = false
    var showAll = false
    var mode: NativeMode = .saved()
    private(set) var variants: Set<NativeMode> = []
    private(set) var systemVariant: NativeMode?
    private(set) var probing = true

    func probeModes() async {
        let probe = launch.helper.deletingLastPathComponent().appendingPathComponent("TemporalProbe")
        let result = await Task.detached(priority: .utility) {
            var supported = Set<NativeMode>()
            var system: NativeMode?
            for mode in [NativeMode.system, .v3, .v4, .bbr] {
                let check = runCommand(probe.path, [mode.rawValue])
                guard check.ok else { continue }
                supported.insert(mode)
                if mode == .system {
                    system = [NativeMode.v3, .v4, .bbr].first {
                        check.output.contains("_MFXTemporalScalingEffect" + $0.rawValue + "\n")
                    }
                }
            }
            return (supported, system)
        }.value
        variants = result.0
        systemVariant = result.1
        probing = false
    }
    var notice: String?
    private var lastLaunch: String?
    private var running: [String: Process] = [:]
    var visibleNotProtonGames: [NotProtonGame] { notProtonGames.filter { showAll || $0.dlssDetected } }
    var visible: [NativeGame] { games.filter { showAll || $0.suggested } }
    var launch: NativeLaunch { NativeLaunch(contents: Bundle.main.bundleURL.appendingPathComponent("Contents"), mode: mode) }

    private(set) var confirmedGames = Set<String>()

    @discardableResult
    func copySteamOption() -> Bool {
        NSPasteboard.general.clearContents()
        return NSPasteboard.general.setString(launch.steamOptions, forType: .string)
    }

    func refreshConfirmations() {
        let options = launch.steamOptions
        var confirmed = Set<String>()
        for game in games {
            guard let id = game.steamID else { continue }
            if SteamSetupRoute.native.confirmed(id, options: options) ||
                SteamSetupRoute.native.confirmed(game.executable.resolvingSymlinksInPath().path, options: options) {
                confirmed.insert(LibraryItem.mac(game).id)
            }
        }
        for game in notProtonGames where SteamSetupRoute.notProton.confirmed(game.id, options: options) {
            confirmed.insert(LibraryItem.notProton(game).id)
        }
        confirmedGames = confirmed
    }

    func refresh(validate path: String? = nil, addedFolder: String? = nil) {
        guard !scanning else { return }
        scanning = true
        notice = nil
        let roots = folders
        let added = UserDefaults.standard.stringArray(forKey: NativeGames.savedKey) ?? []
        Task {
            (games, notProtonGames) = await Task.detached(priority: .utility) { (NativeGames.scan(added: added, folders: roots), NativeGames.notProtonGames()) }.value
            scanning = false
            refreshConfirmations()
            if let addedFolder {
                let prefix = addedFolder == "/" ? "/" : addedFolder + "/"
                let matches = games.filter { $0.id.hasPrefix(prefix) }
                if matches.isEmpty {
                    notice = String(localized: "No Mac games found in this folder. Use Add Game to choose an app directly.")
                } else if !showAll && !matches.contains(where: \.suggested) {
                    notice = String(localized: "Choose All to see games with unconfirmed MetalFX support.")
                }
            }
            if let path, !games.contains(where: { $0.id == path }) {
                notice = String(localized: "Choose a Mac game with an Apple Silicon executable.")
                UserDefaults.standard.set(added.filter { $0 != path }, forKey: NativeGames.savedKey)
            }
        }
    }

    func chooseFolder() {
        let panel = NSOpenPanel()
        panel.title = String(localized: "Add Game Folder…")
        panel.canChooseFiles = false
        panel.canChooseDirectories = true
        guard panel.runModal() == .OK, let path = panel.url?.resolvingSymlinksInPath().path else { return }
        if !folders.contains(path) {
            folders.append(path)
            UserDefaults.standard.set(folders, forKey: NativeGames.folderKey)
        }
        refresh(addedFolder: path)
    }

    func forgetFolder(_ path: String) {
        folders.removeAll { $0 == path }
        UserDefaults.standard.set(folders, forKey: NativeGames.folderKey)
        refresh()
    }

    func choose() {
        let panel = NSOpenPanel()
        panel.allowedContentTypes = [.applicationBundle]
        panel.treatsFilePackagesAsDirectories = false
        panel.directoryURL = NativeGames.standard.first
        guard panel.runModal() == .OK, let path = panel.url?.resolvingSymlinksInPath().path else { return }
        var added = UserDefaults.standard.stringArray(forKey: NativeGames.savedKey) ?? []
        if !added.contains(path) { added.append(path) }
        UserDefaults.standard.set(added, forKey: NativeGames.savedKey)
        refresh(validate: path)
    }

    // A game may have updated since the last scan.
    private func checkedGame(_ target: NativeGame) -> NativeGame? {
        guard let game = visible.first(where: { $0.id == target.id }), !game.signing.unsupported, launch.ready else { return nil }
        if let id = game.steamID, NativeGames.compatibilityIDs(NativeGames.steam)?.contains(id) != false {
            refresh()
            return nil
        }
        guard GameSigning.inspect(game.executable) == game.signing else {
            refresh(validate: game.id)
            return nil
        }
        return game
    }

    @discardableResult
    func playInSteam(_ game: NativeGame) -> Bool {
        notice = nil
        guard let id = checkedGame(game)?.steamID,
              let url = URL(string: "steam://rungameid/" + id), NSWorkspace.shared.open(url) else {
            notice = String(localized: "Could not open Steam.")
            return false
        }
        return true
    }

    func play(_ target: NativeGame) {
        guard let game = checkedGame(target) else { return }
        guard running[game.id] == nil, !NSWorkspace.shared.runningApplications.contains(where: {
            $0.executableURL?.resolvingSymlinksInPath() == game.executable.resolvingSymlinksInPath()
        }) else {
            notice = String(localized: "Quit the running game before launching it with FSR 4.")
            return
        }
        let task = Process()
        task.executableURL = game.executable
        task.currentDirectoryURL = game.executable.deletingLastPathComponent()
        task.environment = launch.environment(ProcessInfo.processInfo.environment, steamID: game.steamID)
        task.terminationHandler = { [weak self] process in
            Task { @MainActor in
                self?.running[game.id] = nil
                if self?.lastLaunch == game.id {
                    self?.notice = process.terminationStatus == 0 ? nil :
                        String(localized: "The game exited with status \(process.terminationStatus). Try launching it normally.")
                }
            }
        }
        do {
            try task.run()
            lastLaunch = game.id
            running[game.id] = task
            notice = nil
        } catch {
            notice = error.localizedDescription
        }
    }
}

/// Launcher tabs. NotProton games start through Steam, so they share its tab.
enum LauncherSection: String, CaseIterable, Sendable {
    case steam, mac, crossover

    var title: String {
        switch self {
        case .steam: "Steam"
        case .mac: "Mac"
        case .crossover: "CrossOver"
        }
    }

    /// The saved tab, or the first one that has something to show.
    static func initial(saved: String, items: [LibraryItem]) -> Self {
        if let section = Self(rawValue: saved) { return section }
        return allCases.first { section in items.contains { $0.section == section } } ?? .steam
    }
}

enum LibraryItem: Identifiable {
    case mac(NativeGame)
    case notProton(NotProtonGame)
    case bottle(Bottle)

    var id: String {
        switch self {
        case .mac(let game): game.id
        case .notProton(let game): "notproton:" + game.id
        case .bottle(let bottle): "bottle:" + bottle.id
        }
    }

    var name: String {
        switch self {
        case .mac(let game): game.name
        case .notProton(let game): game.name
        case .bottle(let bottle): bottle.name
        }
    }

    var section: LauncherSection {
        switch self {
        case .mac(let game): game.steamID == nil ? .mac : .steam
        case .notProton: .steam
        case .bottle: .crossover
        }
    }

    enum Action { case setup, launch, install }

    func action(runtimeReady: Bool, supportsPlugins: Bool, plugin: NotProtonPlugin.State, steamConfirmed: Bool) -> Action {
        switch self {
        case .mac(let game): runtimeReady && !game.signing.unsupported && (game.steamID == nil || steamConfirmed) ? .launch : .setup
        case .notProton: supportsPlugins && plugin == .installed && steamConfirmed ? .launch : .setup
        case .bottle(let bottle): bottle.installed ? .setup : .install
        }
    }

    static func sorted(games: [NativeGame], steam: [NotProtonGame], bottles: [Bottle]) -> [Self] {
        let items = games.map(Self.mac) + steam.map(Self.notProton) + bottles.map(Self.bottle)
        return items.sorted {
            let result = $0.name.localizedStandardCompare($1.name)
            return result == .orderedSame ? $0.id < $1.id : result == .orderedAscending
        }
    }
}
