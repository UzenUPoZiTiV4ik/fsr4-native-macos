import Foundation
import Darwin

struct MFXSwitch {
    private let id: String
    let support: URL
    let runtime: URL
    private let machineDirectory: URL
    init(support: URL, runtime: URL, machineSupport: URL = URL(fileURLWithPath: "/Library/Application Support")) {
        self.machineDirectory = machineSupport.appendingPathComponent("MFXSwitch")
        self.support = support
        self.runtime = runtime
        // A provider ID is a single registry path component. Never infer a missing ID.
        let data = try? Data(contentsOf: runtime.appendingPathComponent("manifest.json"))
        let manifest = data.flatMap { try? JSONDecoder().decode(Manifest.self, from: $0) }
        if let manifest, manifest.schemaVersion == 1, manifest.id.utf8.count <= 255,
           manifest.id.wholeMatch(of: /[A-Za-z0-9_-]+(?:[.][A-Za-z0-9_-]+)+/) != nil {
            id = manifest.id
        } else {
            id = ""
        }
    }

    var directory: URL { support.appendingPathComponent("MFXSwitch") }
    var provider: URL { directory.appendingPathComponent("providers/" + id) }
    var selection: URL { directory.appendingPathComponent("default") }
    private var target: String { "providers/" + id }
    private var modeFile: URL { NativeMode.file(in: support) }
    private var fm: FileManager { .default }

    enum Entry: Equatable {
        case missing, ours, previousCopy(String), other(String), blocked
    }

    // readlink also sees a dangling symlink. Never replace a file or directory.
    private func entry(_ url: URL, expected: URL...) -> Entry {
        do {
            let path = try fm.destinationOfSymbolicLink(atPath: url.path)
            let absolute = (path as NSString).isAbsolutePath ? path :
                url.deletingLastPathComponent().appendingPathComponent(path).path
            return expected.contains(where: { $0.path == absolute }) ? .ours : .other(path)
        } catch {
            var info = stat()
            return lstat(url.path, &info) == -1 && errno == ENOENT ? .missing : .blocked
        }
    }

    private var anrProvider: URL {
        runtime.deletingLastPathComponent().appendingPathComponent(runtime.lastPathComponent + "ANR")
    }
    var anrDirectory: URL { support.appendingPathComponent("fsr4-native-macos/ANR") }
    var hasANR: Bool { fm.isReadableFile(atPath: anrDirectory.appendingPathComponent("current/manifest.json").path) }
    var registration: Entry {
        guard !id.isEmpty else { return .blocked }
        let link = entry(provider, expected: runtime, anrProvider)
        guard case .other(let path) = link else { return link }
        var info = stat()
        if stat(provider.path, &info) == -1 && errno == ENOENT { return .previousCopy(path) }
        guard let data = try? Data(contentsOf: provider.appendingPathComponent("manifest.json")),
              let manifest = try? JSONDecoder().decode(Manifest.self, from: data),
              manifest.schemaVersion == 1, manifest.id == id,
              manifest.overrides.contains("temporal-upscaling") else { return link }
        return .previousCopy(path)
    }
    // Only an absent user default inherits the machine selection. Never write to
    // the machine registry, even when the two scopes contain the same ID.
    private var userDefault: Entry { entry(selection, expected: provider) }
    private var machineDefault: Entry {
        let link = machineDirectory.appendingPathComponent("default")
        let state = entry(link)
        guard case .other(let path) = state else { return state }
        let absolute = (path as NSString).isAbsolutePath ? path : machineDirectory.appendingPathComponent(path).path
        return .other(absolute)
    }
    var current: Entry {
        let user = userDefault
        return user == .missing ? machineDefault : user
    }

    // Lookups by ID are independent of the scope of the default symlink.
    func registeredProvider(_ identifier: String) -> URL? {
        guard !identifier.isEmpty, !identifier.hasPrefix("."), !identifier.contains("/"),
              !identifier.utf8.contains(0) else { return nil }
        for root in [directory, machineDirectory] {
            let url = root.appendingPathComponent("providers").appendingPathComponent(identifier)
            if entry(url) != .missing { return url }
        }
        return nil
    }

    static func library(in provider: URL) -> URL? {
        let folder = provider.resolvingSymlinksInPath()
        let lib = folder.appendingPathComponent("lib/libMFXSwitch.dylib").resolvingSymlinksInPath()
        let resources = folder.deletingLastPathComponent()
        let contents = resources.deletingLastPathComponent()
        let inFrameworks = resources.lastPathComponent == "Resources" &&
            contents.lastPathComponent == "Contents" && contents.deletingLastPathComponent().pathExtension == "app" &&
            lib.path.hasPrefix(contents.appendingPathComponent("Frameworks").path + "/")
        guard lib.path.hasPrefix(folder.path + "/") || inFrameworks,
              FileManager.default.isReadableFile(atPath: lib.path),
              (try? lib.resourceValues(forKeys: [.isRegularFileKey]).isRegularFile) == true else { return nil }
        return lib
    }

    var mode: NativeMode {
        NativeMode.saved(in: support)
    }

    func setMode(_ mode: NativeMode) throws {
        try fm.createDirectory(at: modeFile.deletingLastPathComponent(), withIntermediateDirectories: true)
        try Data(mode.rawValue.utf8).write(to: modeFile, options: .atomic)
    }

    func registerAtLaunch() throws {
        switch registration {
        case .blocked, .other: return
        case .missing, .ours, .previousCopy: try register()
        }
        if current == .missing { try makeDefault() }
    }

    func register() throws {
        let withANR = hasANR
        let folder = withANR ? anrProvider : runtime
        guard !id.isEmpty, Self.library(in: folder) != nil,
              let data = try? Data(contentsOf: folder.appendingPathComponent("manifest.json")),
              let manifest = try? JSONDecoder().decode(Manifest.self, from: data),
              manifest.id == id, manifest.schemaVersion == 1,
              manifest.overrides.contains("temporal-upscaling"),
              manifest.overrides.contains("frame-generation") == withANR
        else { throw CocoaError(.fileReadCorruptFile) }
        let existing = registration
        switch existing {
        case .missing:
            try fm.createDirectory(at: provider.deletingLastPathComponent(), withIntermediateDirectories: true)
            try fm.createSymbolicLink(atPath: provider.path, withDestinationPath: folder.path)
        case .ours, .previousCopy:
            if entry(provider, expected: folder) == .ours { return }
            // Swap only this app's provider. Leave the user's default link intact.
            let temp = directory.appendingPathComponent("." + UUID().uuidString)
            try fm.createSymbolicLink(atPath: temp.path, withDestinationPath: folder.path)
            defer { _ = unlink(temp.path) }
            guard registration == existing else { throw CocoaError(.fileWriteFileExists) }
            if rename(temp.path, provider.path) != 0 { throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO) }
        default: throw CocoaError(.fileWriteFileExists)
        }
    }

    private struct Manifest: Decodable {
        let schemaVersion: Int
        let id: String
        let name: String
        let overrides: [String]
    }

    // Rank the registration itself. The target can predate the symlink by years.
    func newestAlternative() throws -> String? {
        let providers = provider.deletingLastPathComponent()
        var best: (id: String, seconds: Int, nanos: Int)?
        for url in try fm.contentsOfDirectory(at: providers, includingPropertiesForKeys: nil, options: .skipsHiddenFiles) {
            let id = url.lastPathComponent
            var info = stat()
            guard id != self.id, lstat(url.path, &info) == 0 else { continue }
            let created = info.st_birthtimespec
            if let best {
                if created.tv_sec < best.seconds { continue }
                if created.tv_sec == best.seconds && (created.tv_nsec < best.nanos ||
                    (created.tv_nsec == best.nanos && id >= best.id)) { continue }
            }
            let folder = url.resolvingSymlinksInPath()
            let metadata = folder.appendingPathComponent("manifest.json")
            guard Self.library(in: folder) != nil,
                  (try? metadata.resourceValues(forKeys: [.isRegularFileKey]).isRegularFile) == true,
                  let data = try? Data(contentsOf: metadata),
                  let manifest = try? JSONDecoder().decode(Manifest.self, from: data),
                  manifest.id == id, manifest.schemaVersion == 1, !manifest.name.isEmpty,
                  !manifest.overrides.isEmpty else { continue }
            best = (id, created.tv_sec, created.tv_nsec)
        }
        return best?.id
    }

    private func replaceSelection(with destination: String, expecting previous: Entry) throws {
        let temp = directory.appendingPathComponent("." + UUID().uuidString)
        try fm.createSymbolicLink(atPath: temp.path, withDestinationPath: destination)
        defer { _ = unlink(temp.path) }
        guard userDefault == previous, registration == .ours else { throw CocoaError(.fileWriteFileExists) }
        if rename(temp.path, selection.path) != 0 { throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO) }
    }

    func makeDefault(replacing approved: String? = nil) throws {
        let existing = registration
        if case .previousCopy = existing {
            // The default can already reference our provider ID through an older app.
            let selected = current
            guard selected == .ours || selected == .missing || approved.map({ selected == .other($0) }) == true
            else { throw CocoaError(.fileWriteFileExists) }
            try register()
        }
        guard registration == .ours else { throw CocoaError(.fileNoSuchFile) }
        switch current {
        case .ours: return
        case .missing:
            // Creation fails if another provider claimed the default meanwhile.
            try fm.createSymbolicLink(atPath: selection.path, withDestinationPath: target)
        case .other(let previous) where previous == approved:
            if userDefault == .missing {
                guard current == .other(previous) else { throw CocoaError(.fileWriteFileExists) }
                try fm.createSymbolicLink(atPath: selection.path, withDestinationPath: target)
            } else {
                try replaceSelection(with: target, expecting: .other(previous))
            }
        default: throw CocoaError(.fileWriteFileExists)
        }
    }

    func clearDefault() throws {
        guard registration == .ours, current == .ours else { return }
        if machineDefault == .missing, let id = try newestAlternative() {
            try replaceSelection(with: "providers/" + id, expecting: .ours)
        } else if current == .ours && registration == .ours {
            try unlinkEntry(selection)
        }
    }

    func unregister() throws {
        guard registration == .ours else { return }
        try clearDefault()
        if registration == .ours { try unlinkEntry(provider) }
    }

    private func unlinkEntry(_ url: URL) throws {
        if unlink(url.path) != 0 { throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO) }
    }
}
