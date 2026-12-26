import Foundation

struct NotProtonGame: Identifiable, Sendable, Equatable {
    let id: String
    let name: String
    let installation: URL
    var dlssDetected = false
    var isShortcut = false
    var launchURL: URL? {
        guard let number = UInt32(id), number > 0 else { return nil }
        // Steam maps tools by a 32-bit AppID, but launches shortcuts by a 64-bit game ID.
        let gameID = isShortcut ? (UInt64(number) << 32) | 0x0200_0000 : UInt64(number)
        return URL(string: "steam://rungameid/\(gameID)")
    }
}

/// Only the user plugin directory and our private runtime are managed here.
/// Steam owns activation of the switch for each AppID.
struct NotProtonPlugin: Sendable {
    let home: URL
    let launch: NativeLaunch
    private let relative = ".local/share/fsr4-mac/notproton"
    private var fm: FileManager { .default }
    var root: URL { home.appendingPathComponent(relative) }
    var config: URL { home.appendingPathComponent("Library/Application Support/notproton/plugins/60-fsr4-mac.conf") }
    private var marker: URL { root.appendingPathComponent(".fsr4-managed") }
    private var owned: Bool {
        (try? root.resourceValues(forKeys: [.isSymbolicLinkKey]).isSymbolicLink) == false &&
        (try? String(contentsOf: marker, encoding: .utf8)) == "org.fsr4mac.notproton.v1"
    }

    var configuration: Data { configuration(legacy: false, grouped: true) }

    private func configuration(legacy: Bool, grouped: Bool = false) -> Data {
        var settings = launch.environment([:]).filter { $0.key.hasPrefix("FSR4_") }
        if legacy {
            settings["FSR4_GLOBAL_MODE"] = nil
        } else {
            settings["FSR4_GLOBAL_MODE"] = "1"
            settings["FSR4_PROFILE"] = nil
            settings["FSR4_VERSION"] = nil
        }
        settings["FSR4_ROOT"] = "~/\(relative)"
        let lines = settings.keys.sorted().map { "env = \($0)=\(settings[$0]!)" }
        let header = """
        [NOTPROTON_FSR4_MAC]
        name = FSR 4 for Mac
        label = FSR 4
        description = Replace MetalFX Temporal with \(legacy ? "FSR 4 " + launch.mode.rawValue : "the mode selected in FSR4Mac"). Enable DLSS in supported games.
        inject = 1
        requires = \(relative)/libfsr4hook.dylib
        """
        let group = grouped ? ["group = FSR4Mac"] : []
        return Data(([header] + group + lines + [""]).joined(separator: "\n").utf8)
    }

    enum State: Equatable {
        case absent, installed, repair, conflict

        // Installation is available before Steam discovers any games.
        var needsInstallation: Bool { self == .absent || self == .repair }
    }

    var state: State {
        let hasRoot = fm.fileExists(atPath: root.path)
        if hasRoot && !owned { return .conflict }
        guard fm.fileExists(atPath: config.path) else { return hasRoot ? .repair : .absent }
        guard let bytes = try? Data(contentsOf: config) else { return .conflict }
        if bytes != configuration {
            for grouped in [true, false] {
                let current = configuration(legacy: false, grouped: grouped)
                let previous = String(decoding: current, as: UTF8.self)
                    .replacingOccurrences(of: "the mode selected in FSR4Mac", with: "the selected launcher mode")
                if bytes == current || bytes == Data(previous.utf8) { return .repair }
            }
            // Recognize older managed files for explicit update or removal.
            for mode in [NativeMode.full, .lite] {
                let candidate = NativeLaunch(contents: launch.contents, mode: mode)
                if bytes == NotProtonPlugin(home: home, launch: candidate).configuration(legacy: true) {
                    return .repair
                }
            }
            return .conflict
        }
        guard owned, fm.isReadableFile(atPath: root.appendingPathComponent("libfsr4hook.dylib").path),
              fm.fileExists(atPath: root.appendingPathComponent("build/runtime-msl-v1").path)
        else { return .repair }
        // An FSR4Mac update can replace the hook without changing the Steam config.
        for file in ["libfsr4hook.dylib", "build/anr_helpers.metal"] {
            let bundled = launch.root.appendingPathComponent(file).resolvingSymlinksInPath()
            if fm.fileExists(atPath: bundled.path),
               !fm.contentsEqual(atPath: bundled.path, andPath: root.appendingPathComponent(file).path) {
                return .repair
            }
        }
        return .installed
    }

    func install() throws {
        guard launch.ready else { throw CocoaError(.fileReadNoSuchFile) }
        guard state != .conflict else { throw CocoaError(.fileWriteFileExists) }
        let parent = root.deletingLastPathComponent()
        try fm.createDirectory(at: parent, withIntermediateDirectories: true)
        try fm.createDirectory(at: config.deletingLastPathComponent(), withIntermediateDirectories: true)
        let stage = parent.appendingPathComponent(UUID().uuidString)
        defer { try? fm.removeItem(at: stage) }
        try fm.createDirectory(at: stage, withIntermediateDirectories: false)
        for name in ["libfsr4hook.dylib", "build", "src", "third_party"] {
            let source = launch.root.appendingPathComponent(name).resolvingSymlinksInPath()
            if fm.fileExists(atPath: source.path) {
                try fm.copyItem(at: source, to: stage.appendingPathComponent(name))
            }
        }
        try Data("org.fsr4mac.notproton.v1".utf8).write(to: stage.appendingPathComponent(marker.lastPathComponent))
        let previous = parent.appendingPathComponent(UUID().uuidString)
        let replacing = owned
        if replacing { try fm.moveItem(at: root, to: previous) }
        do {
            try fm.moveItem(at: stage, to: root)
            try configuration.write(to: config, options: .atomic)
        } catch {
            if owned { try? fm.removeItem(at: root) }
            if replacing { try? fm.moveItem(at: previous, to: root) }
            throw error
        }
        if replacing { try fm.removeItem(at: previous) }
    }

    func remove() throws {
        guard state != .conflict else { throw CocoaError(.fileWriteFileExists) }
        if fm.fileExists(atPath: config.path) { try fm.removeItem(at: config) }
        if owned { try fm.removeItem(at: root) }
    }

    static func supportsPlugins(_ version: String) -> Bool {
        version.compare("1.3.0", options: .numeric) != .orderedAscending
    }
}
