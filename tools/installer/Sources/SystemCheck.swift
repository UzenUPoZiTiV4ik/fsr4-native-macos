import AppKit
import Foundation
import Metal

/// One row of the requirements list.
struct Requirement: Identifiable, Sendable {
    enum Kind: String, Sendable { case rosetta, crossover }

    /// How the user (or the app) fixes a missing requirement.
    enum Fix: Sendable {
        case open(URL)
        /// Shell command run with administrator privileges.
        case administrator(String)
        /// Let the user pick a CrossOver.app that was not found automatically.
        case chooseCrossOver
    }

    let kind: Kind
    let title: String
    let ok: Bool
    let detail: String
    var fix: Fix? = nil
    var fixTitle: String? = nil
    var secondaryFix: Fix? = nil
    var secondaryFixTitle: String? = nil
    /// The app the check found (CrossOver.app); passed on to the install script.
    var location: URL? = nil

    var id: Kind { kind }
}

enum SystemCheck {
    static let crossoverSite = URL(string: "https://www.codeweavers.com/crossover")!
    static let crossoverBundleID = "com.codeweavers.CrossOver"
    static let crossoverMarker = "Contents/SharedSupport/CrossOver"
    /// D3DMetal inside a CrossOver.app, in order of preference (as in crossover_fsr4.py).
    /// CrossOver 26 moved GPTK 3 to lib64; earlier builds ship it under lib.
    static let d3dmetalPaths = ["Contents/SharedSupport/CrossOver/lib64/apple_gptk/external/D3DMetal.framework",
                                "Contents/SharedSupport/CrossOver/lib64/apple_gptk3/external/D3DMetal.framework",
                                "Contents/SharedSupport/CrossOver/lib/apple_gptk/external/D3DMetal.framework",
                                "Contents/SharedSupport/CrossOver/lib/apple_gptk3/external/D3DMetal.framework"]
    static let chosenCrossOverKey = "CrossOverApp"
    static let crossoverOverrideVariable = "FSR4_INSTALLER_CROSSOVER"

    /// A CrossOver.app under any name: copies get renamed (CrossOver_patched.app,
    /// CrossOver Preview-20261006.app).
    static func isCrossOver(_ app: URL) -> Bool {
        var directory: ObjCBool = false
        return app.pathExtension == "app"
            && FileManager.default.fileExists(atPath: app.appendingPathComponent(crossoverMarker).path, isDirectory: &directory)
            && directory.boolValue
    }

    static func d3dmetal(in app: URL) -> URL? {
        d3dmetalPaths.map(app.appendingPathComponent).first { FileManager.default.fileExists(atPath: $0.path) }
    }

    /// CrossOver copies in `folders`: the standard names first, then any renamed
    /// copy directly in a folder or one subfolder down. Same order as
    /// crossover_apps() in tools/crossover/crossover_fsr4.py.
    static func crossoverApps(in folders: [URL]) -> [URL] {
        let fm = FileManager.default
        var found: [URL] = []
        func add(_ app: URL) {
            if !found.contains(where: { $0.path == app.path }) && isCrossOver(app) { found.append(app) }
        }
        func apps(in folder: URL) -> [String] {
            ((try? fm.contentsOfDirectory(atPath: folder.path)) ?? []).sorted { $0.lowercased() < $1.lowercased() }
        }
        for folder in folders {
            for name in ["CrossOver.app", "CrossOver Preview.app"] { add(folder.appendingPathComponent(name)) }
        }
        for folder in folders {
            for name in apps(in: folder) where !name.hasPrefix(".") {
                let entry = folder.appendingPathComponent(name)
                if entry.pathExtension == "app" {
                    add(entry)
                } else {
                    for sub in apps(in: entry) where sub.hasSuffix(".app") { add(entry.appendingPathComponent(sub)) }
                }
            }
        }
        return found
    }

    /// Every CrossOver this Mac knows about: the Applications folders, then
    /// copies LaunchServices has seen elsewhere (other disks). The copy the
    /// user picked with Choose… comes first.
    static var crossoverApps: [URL] {
        let home = FileManager.default.homeDirectoryForCurrentUser
        var apps = crossoverApps(in: [URL(fileURLWithPath: "/Applications"), home.appendingPathComponent("Applications")])
        for app in NSWorkspace.shared.urlsForApplications(withBundleIdentifier: crossoverBundleID)
        where !apps.contains(where: { $0.path == app.path }) && isCrossOver(app) {
            apps.append(app)
        }
        if let override = crossoverOverride {
            apps.removeAll { $0.path == override.path }
            apps.insert(override, at: 0)
        }
        if let chosen = chosenCrossOver {
            apps.removeAll { $0.path == chosen.path }
            apps.insert(chosen, at: 0)
        }
        return apps
    }

    /// Test-only: FSR4_INSTALLER_CROSSOVER selects a CrossOver copy outside
    /// /Applications, so the end-to-end test never patches a real install.
    static var crossoverOverride: URL? {
        guard let path = ProcessInfo.processInfo.environment[crossoverOverrideVariable], !path.isEmpty else { return nil }
        let app = URL(fileURLWithPath: path)
        return isCrossOver(app) ? app : nil
    }

    /// CrossOver.app picked with Choose…, while it still exists.
    static var chosenCrossOver: URL? {
        get {
            guard let path = UserDefaults.standard.string(forKey: chosenCrossOverKey) else { return nil }
            let app = URL(fileURLWithPath: path)
            return isCrossOver(app) ? app : nil
        }
        set { UserDefaults.standard.set(newValue?.path, forKey: chosenCrossOverKey) }
    }

    static func bottleRequirements() -> [Requirement] {
        [checkRosetta(), checkCrossOver()]
    }

    // MARK: Rosetta

    static func checkRosetta() -> Requirement {
        let title = String(localized: "Rosetta 2")
        if runCommand("/usr/bin/arch", ["-x86_64", "/usr/bin/true"]).ok {
            return Requirement(kind: .rosetta, title: title, ok: true, detail: String(localized: "Installed"))
        }
        return Requirement(kind: .rosetta, title: title, ok: false,
                           detail: String(localized: "The bottle installer runs Intel smoke tests and needs x86_64 execution."),
                           fix: .administrator("/usr/sbin/softwareupdate --install-rosetta --agree-to-license"),
                           fixTitle: String(localized: "Install"))
    }

    // MARK: CrossOver

    static func checkCrossOver() -> Requirement {
        let title = String(localized: "CrossOver 24+")
        let apps = crossoverApps
        let choose = String(localized: "Choose…")
        // A copy picked by hand is used as is, never swapped for another one.
        let candidates = chosenCrossOver.map { [$0] } ?? apps
        if let app = candidates.first(where: { d3dmetal(in: $0) != nil }) {
            let version = (NSDictionary(contentsOf: app.appendingPathComponent("Contents/Info.plist"))?["CFBundleShortVersionString"] as? String).map { " \($0)" } ?? ""
            let folder = (app.deletingLastPathComponent().path as NSString).abbreviatingWithTildeInPath
            var requirement = Requirement(kind: .crossover, title: title, ok: true,
                                          detail: "\(app.deletingPathExtension().lastPathComponent)\(version) · \(folder)",
                                          location: app)
            if apps.count > 1 {
                requirement.fix = .chooseCrossOver
                requirement.fixTitle = String(localized: "Change…")
            }
            return requirement
        }
        let detail = apps.isEmpty
            ? String(localized: "Runs the Windows game. Not found in /Applications or ~/Applications: install it, or choose where it is.")
            : String(localized: "This CrossOver has no D3DMetal. Update to version 24 or newer, or choose another copy.")
        return Requirement(kind: .crossover, title: title, ok: false, detail: detail,
                           fix: .chooseCrossOver, fixTitle: choose,
                           secondaryFix: .open(crossoverSite), secondaryFixTitle: String(localized: "Download"))
    }

    /// A wineserver runs while any CrossOver bottle is open.
    static func bottleRunning() -> Bool {
        runCommand("/usr/bin/pgrep", ["-x", "wineserver"]).ok
    }
}

/// The Mac's chip and which FSR backend it gets (see src/common/fsr4_device.h).
enum Chip {
    static var name: String {
        var size = 0
        guard sysctlbyname("machdep.cpu.brand_string", nil, &size, nil, 0) == 0, size > 0 else { return "Mac" }
        var bytes = [UInt8](repeating: 0, count: size)
        guard sysctlbyname("machdep.cpu.brand_string", &bytes, &size, nil, 0) == 0 else { return "Mac" }
        return String(decoding: bytes.prefix { $0 != 0 }, as: UTF8.self)
    }

    /// Apple GPU family 10 (M5 and newer) runs FSR's INT8 network natively.
    static let hasNeuralAccelerators: Bool = {
        guard let device = MTLCreateSystemDefaultDevice(),
              let family = MTLGPUFamily(rawValue: 1010) else { return false }
        return device.supportsFamily(family)
    }()
}
