import Darwin
import Foundation

enum SteamSetupRoute: UInt32, Sendable {
    case native = 1, notProton = 2

    func key(_ id: String) -> String {
        (self == .native ? "nativeSteamLoaded." : "notProtonLoaded.") + id
    }

    func confirmed(_ id: String, options: String, defaults: UserDefaults = .standard) -> Bool {
        switch self {
        case .native: defaults.string(forKey: key(id)) == options
        case .notProton: defaults.bool(forKey: key(id))
        }
    }
}

struct HookActivity: Identifiable, Equatable, Sendable {
    let id: pid_t
    let name: String
    let secondsSinceFrame: UInt64?
    let metrics: String?
    let fallback: Bool
    let steamID: UInt32
    let steamRoute: SteamSetupRoute?
    var session = ""
    var frameGeneration: FrameGenerationActivity?

    struct FrameGenerationActivity: Equatable, Sendable {
        let age: UInt64
        let source: UInt64
        let gpuNs: UInt64

        var message: String {
            let provider: String
            switch source {
            case 2: provider = "ANR 2×"
            case 3: provider = "ANR 3×"
            case 4: provider = String(localized: "System MetalFX fallback")
            default: provider = "MetalFX"
            }
            var label = age == 0 ? String(localized: "Frame generation active") : String(localized: "Frame generation paused")
            label += " · " + provider
            if gpuNs > 0 {
                label += " · " + (Double(gpuNs) / 1_000_000).formatted(.number.precision(.fractionLength(2))) + " ms"
            }
            return label
        }
    }

    private var hasFrames: Bool { secondsSinceFrame != nil || frameGeneration != nil }

    func rememberSteamSetup(options: String, defaults: UserDefaults = .standard) {
        guard let steamRoute else { return }
        let id: String
        if steamID != 0 {
            id = String(steamID)
        } else {
            // Wine executables can host many games. Only a native helper can use this fallback.
            guard steamRoute == .native else { return }
            var path = [CChar](repeating: 0, count: 4096)
            guard proc_pidpath(self.id, &path, UInt32(path.count)) > 0 else { return }
            id = URL(fileURLWithPath: String(decoding: path.prefix { $0 != 0 }.map { UInt8(bitPattern: $0) },
                                             as: UTF8.self)).resolvingSymlinksInPath().path
        }
        guard !steamRoute.confirmed(id, options: options, defaults: defaults) else { return }
        switch steamRoute {
        case .native: defaults.set(options, forKey: steamRoute.key(id))
        case .notProton: defaults.set(true, forKey: steamRoute.key(id))
        }
    }

    // Wine also loads the plugin in its services and in game bootstrappers.
    // A successful frame always takes precedence over executable-name heuristics.
    private static let helpers: Set<String> = [
        "steam.exe", "steamwebhelper.exe", "steamservice.exe", "services.exe",
        "gameoverlayui.exe", "gameoverlayui64.exe",
        "winedevice.exe", "explorer.exe", "plugplay.exe", "svchost.exe",
        "rpcss.exe", "wineboot.exe", "winemenubuilder.exe", "conhost.exe",
        "wineserver", "wineserver64", "crashreportclient.exe", "crashpad_handler.exe", "werfault.exe"
    ]

    private var isHelper: Bool {
        let executable = name.lowercased()
        // Expedition 33's Steam bootstrapper can outlive its shipping process.
        return Self.helpers.contains(executable) ||
            (steamRoute == .notProton && executable == "expedition33_steam.exe")
    }

    static func gameHosts(_ hosts: [Self], inGameFolder: (Self) -> Bool) -> [Self] {
        let rendering = Set(hosts.filter {
            $0.steamRoute == .notProton && $0.steamID != 0 && $0.hasFrames
        }.map(\.steamID))
        return hosts.filter { host in
            if host.hasFrames { return true }
            if host.isHelper { return false }
            guard host.steamRoute == .notProton else { return true }
            return !rendering.contains(host.steamID) && inGameFolder(host)
        }
    }

    func displayName(titles: [String: String]) -> String {
        guard steamRoute == .notProton, steamID != 0, let title = titles[String(steamID)],
              !title.isEmpty else { return name }
        return isHelper ? "\(title) · \(name)" : title
    }

    private var lastActivity: UInt64 { min(secondsSinceFrame ?? .max, frameGeneration?.age ?? .max) }
    var active: Bool { lastActivity < 1 }
    var recent: Bool { lastActivity < 10 }

    enum Indicator { case loaded, recent, active }
    var indicator: Indicator { active ? .active : (recent ? .recent : .loaded) }

    var message: String {
        guard let secondsSinceFrame else {
            if steamRoute == .notProton {
                return String(localized: "Loaded, but upscaling is not active. Select DLSS Super Resolution in the game.")
            }
            return String(localized: "Loaded, but upscaling is not active. Make sure MetalFX is selected as the upscaler.")
        }
        var label: String
        if secondsSinceFrame == 0 {
            label = String(localized: "Upscaling active")
        } else {
            let interval = RelativeDateTimeFormatter().localizedString(fromTimeInterval: -Double(secondsSinceFrame))
            label = String(localized: "Loaded, active \(interval).")
        }
        if fallback && secondsSinceFrame < 10 { label += " · " + String(localized: "System MetalFX fallback") }
        return metrics.map { label + " · " + $0 } ?? label
    }

    static let directory = URL.cachesDirectory.appendingPathComponent("fsr4-native-macos/activity-v1")

    static func snapshot(in folder: URL = directory, now: UInt64? = nil) -> [Self] {
        let files = (try? FileManager.default.contentsOfDirectory(at: folder, includingPropertiesForKeys: nil)) ?? []
        var hosts = [pid_t: Self]()
        for file in files where file.pathExtension == "live" {
            let parts = file.deletingPathExtension().lastPathComponent.split(separator: "-", maxSplits: 1)
            guard parts.count == 2, let pid = pid_t(parts[0]), pid > 0, UUID(uuidString: String(parts[1])) != nil else { continue }
            let fd = open(file.path, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC)
            guard fd >= 0 else { continue }
            defer { close(fd) }
            var info = stat()
            guard fstat(fd, &info) == 0, info.st_mode & S_IFMT == S_IFREG, info.st_uid == getuid() else { continue }
            // Only the hook holds this lock. An unlocked record survived a crash.
            if flock(fd, LOCK_EX | LOCK_NB) == 0 {
                unlink(file.path)
                continue
            }
            guard errno == EWOULDBLOCK else { continue }
            // Legacy hooks publish only the first word, the last successful encode.
            var record = (UInt64(0), UInt64(0), UInt64(0), UInt64(0), UInt64(0), UInt32(0), UInt32(0),
                          UInt64(0), UInt64(0), UInt64(0))
            let count = withUnsafeMutableBytes(of: &record) { read(fd, $0.baseAddress, $0.count) }
            guard count == 8 || count == 24 || count == 32 || count == 40 || count == 48 || count == 72 else { continue }
            let (last, dimensions, fps, fallback, gpuNs, steamID, route, fgLast, fgGpuNs, fgSource) = record
            var bytes = [CChar](repeating: 0, count: 256)
            guard proc_name(pid, &bytes, UInt32(bytes.count)) > 0 else { continue }
            let name = String(decoding: bytes.prefix { $0 != 0 }.map { UInt8(bitPattern: $0) }, as: UTF8.self)
            let now = now ?? clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW)
            let age = last != 0 && last <= now ? (now - last) / 1_000_000_000 : nil
            var fg: FrameGenerationActivity?
            if (1...4).contains(fgSource), fgLast > 0, fgLast <= now, now - fgLast < 60_000_000_000 {
                fg = FrameGenerationActivity(age: (now - fgLast) / 1_000_000_000, source: fgSource, gpuNs: fgGpuNs)
            }
            if let existing = hosts[pid], existing.lastActivity <= min(age ?? .max, fg?.age ?? .max) { continue }
            var metrics: String?
            if let age, age < 60, dimensions != 0 {
                let sizes = [0, 16, 32, 48].map { UInt16(truncatingIfNeeded: dimensions >> $0) }
                let resolution = "\(sizes[0])×\(sizes[1]) → \(sizes[2])×\(sizes[3])"
                var text = resolution
                if fps > 0 { text += " · \(fps) FPS" }
                if gpuNs > 0 {
                    let ms = (Double(gpuNs) / 1_000_000).formatted(.number.precision(.fractionLength(2)))
                    text += " · " + String(localized: "Upscaler \(ms) ms")
                }
                metrics = text
            }
            hosts[pid] = Self(id: pid, name: name, secondsSinceFrame: age, metrics: metrics, fallback: fallback != 0,
                              steamID: steamID, steamRoute: SteamSetupRoute(rawValue: route), session: file.lastPathComponent,
                              frameGeneration: fg)
        }
        return hosts.values.sorted { $0.id < $1.id }
    }
}

// Only inspect a Wine process once per hook session. PIDs can be reused.
actor GameActivityScanner {
    private var matches: [String: Bool] = [:]
    private var folders: [UInt32: URL] = [:]

    func snapshot(installations: [UInt32: URL]) -> [HookActivity] {
        if installations != folders {
            folders = installations
            matches.removeAll()
        }
        let hosts = HookActivity.snapshot()
        let sessions = Set(hosts.map(\.session))
        matches = matches.filter { sessions.contains($0.key) }
        return HookActivity.gameHosts(hosts) { host in
            guard let folder = installations[host.steamID] else { return false }
            if let match = matches[host.session] { return match }
            guard let executable = Self.wineExecutable(host.id) else { return false }
            let match = Self.contains(executable, in: folder, appID: host.steamID)
            matches[host.session] = match
            return match
        }
    }

    // macOS reports the Wine loader via proc_pidpath. Wine sets argv[0] to
    // the Windows executable. Later arguments can name a game launched by Steam.
    static func wineExecutable(_ pid: pid_t) -> String? {
        var mib = [CTL_KERN, KERN_PROCARGS2, pid]
        var size = 0
        guard sysctl(&mib, 3, nil, &size, nil, 0) == 0, size > 4, size <= 4 * 1024 * 1024 else { return nil }
        var bytes = [UInt8](repeating: 0, count: size)
        guard sysctl(&mib, 3, &bytes, &size, nil, 0) == 0 else { return nil }
        // Skip argc, the macOS executable path and its NUL padding.
        let first = bytes.prefix(size).dropFirst(MemoryLayout<Int32>.size)
            .drop(while: { $0 != 0 }).drop(while: { $0 == 0 }).prefix(while: { $0 != 0 })
        return first.isEmpty ? nil : String(bytes: first, encoding: .utf8)
    }

    static func contains(_ executable: String, in installation: URL, appID: UInt32,
                         steamRoot: URL = NativeGames.steam) -> Bool {
        let path = executable.replacingOccurrences(of: "\\", with: "/")
        guard path.lowercased().hasSuffix(".exe") else { return false }
        let file: URL
        if path.hasPrefix("/") {
            file = URL(fileURLWithPath: path)
        } else {
            guard let drive = path.first, drive.isASCII, drive.isLetter,
                  path.dropFirst().hasPrefix(":/") else { return false }
            // A Steam game keeps its Wine prefix in its own library. Shortcuts can
            // live anywhere, and their prefixes stay in Steam's main library.
            let common = installation.deletingLastPathComponent()
            let library = common.deletingLastPathComponent()
            let drivePath = "compatdata/\(appID)/pfx/dosdevices/\(drive.lowercased()):"
            let localDrive = library.appendingPathComponent(drivePath)
            let isInLibrary = common.lastPathComponent == "common" && library.lastPathComponent == "steamapps" &&
                FileManager.default.fileExists(atPath: localDrive.path)
            let mapping = isInLibrary ? localDrive : steamRoot.appendingPathComponent(drivePath)
            file = mapping.resolvingSymlinksInPath().appendingPathComponent(String(path.dropFirst(3)))
        }
        let root = installation.resolvingSymlinksInPath().standardizedFileURL.path
        let target = file.resolvingSymlinksInPath().standardizedFileURL.path
        return target.hasPrefix(root + "/") && FileManager.default.fileExists(atPath: target)
    }
}
