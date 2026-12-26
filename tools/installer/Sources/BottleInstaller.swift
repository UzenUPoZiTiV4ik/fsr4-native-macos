// SPDX-License-Identifier: MIT
// Shared by the launcher and the standalone CrossOver release. No developer tools at install time.
import Foundation
import Darwin
import CryptoKit

struct InstallFailure: LocalizedError {
    let errorDescription: String?
    init(_ message: String) { errorDescription = message }
}

struct FrameworkAccessError: LocalizedError {
    let directory: URL
    let reason: String

    var errorDescription: String? {
        "Cannot write to \(directory.path) (\(reason)). Check Privacy & Security → App Management for the app running the installer."
    }

    // A successful probe doesn't guarantee macOS will allow the actual copy or swap.
    static func withGuidance(in directory: URL, _ operation: () throws -> Void) throws {
        do {
            try operation()
        } catch {
            var cause: NSError? = error as NSError
            while let current = cause {
                if (current.domain == NSCocoaErrorDomain &&
                    [NSFileReadNoPermissionError, NSFileWriteNoPermissionError].contains(current.code)) ||
                   (current.domain == NSPOSIXErrorDomain && [Int(EACCES), Int(EPERM)].contains(current.code)) {
                    throw FrameworkAccessError(directory: directory, reason: error.localizedDescription)
                }
                cause = current.userInfo[NSUnderlyingErrorKey] as? NSError
            }
            throw error
        }
    }

    static func check(_ directory: URL) throws {
        // File mode bits cannot tell us whether App Management permits a write.
        // Use an exclusive, empty file in the exact directory we will modify.
        let file = directory.appendingPathComponent(".fsr4-write-test-" + UUID().uuidString)
        let descriptor = open(file.path, O_CREAT | O_EXCL | O_WRONLY | O_CLOEXEC, 0o600)
        if descriptor < 0 {
            let code = errno
            if code == EACCES || code == EPERM {
                throw FrameworkAccessError(directory: directory, reason: String(cString: strerror(code)))
            }
            throw InstallFailure("Cannot write to \(directory.path) (\(String(cString: strerror(code)))).")
        }
        defer { close(descriptor) }
        try withGuidance(in: directory) { try FileManager.default.removeItem(at: file) }
    }
}

// Stage every replacement next to its destination. Keep the previous file until
// the loader probe and bottle write succeed, including on a shared-hook update.
private final class Changes {
    let fm = FileManager.default
    private var undo: [() -> Void] = []
    private var garbage: [URL] = []

    func finish(commit: Bool) {
        if !commit { for revert in undo.reversed() { revert() } }
        if commit { for url in garbage { try? fm.removeItem(at: url) } }
    }

    func replaceFrameworkFile(_ destination: URL, with source: URL?) throws {
        try FrameworkAccessError.withGuidance(in: destination.deletingLastPathComponent()) {
            try replace(destination, with: source)
        }
    }

    func replace(_ destination: URL, with source: URL?) throws {
        let parent = destination.deletingLastPathComponent()
        try fm.createDirectory(at: parent, withIntermediateDirectories: true)
        let temp = parent.appendingPathComponent(".fsr4-" + UUID().uuidString)
        if let source {
            do { try fm.copyItem(at: source, to: temp) }
            catch {
                try? fm.removeItem(at: temp)
                throw error
            }
        }
        let exists = fm.fileExists(atPath: destination.path)
        if exists && source != nil {
            guard renamex_np(temp.path, destination.path, UInt32(RENAME_SWAP)) == 0 else {
                let code = errno
                try? fm.removeItem(at: temp)
                throw NSError(domain: NSPOSIXErrorDomain, code: Int(code),
                              userInfo: [NSLocalizedDescriptionKey: "Could not replace \(destination.path) (\(String(cString: strerror(code))))."])
            }
            undo.append {
                if renamex_np(temp.path, destination.path, UInt32(RENAME_SWAP)) != 0 {
                    print("Rollback failed. Previous version retained at \(temp.path)")
                    return
                }
                try? FileManager.default.removeItem(at: temp)
            }
        } else if exists {
            try fm.moveItem(at: destination, to: temp)
            undo.append { try? FileManager.default.moveItem(at: temp, to: destination) }
        } else if source != nil {
            try fm.moveItem(at: temp, to: destination)
            undo.append { try? FileManager.default.removeItem(at: destination) }
        }
        if exists { garbage.append(temp) }
    }
}

struct BottleInstaller {
    private let hook = "libfsr4hook.dylib"
    private let fm = FileManager.default
    private let root = Payload.installRoot.resolvingSymlinksInPath()
    private var dist: URL { root.appendingPathComponent("dist/crossover") }
    private var runtime: URL { tools.deletingLastPathComponent().appendingPathComponent("NativeRuntime") }
    private var assets: URL { root.appendingPathComponent("BottleRuntime") }
    let tools: URL
    var intelAvailable = SystemCheck.canLoadIntelCode()
    let log: (String) -> Void
    private let frameworkKey = "FSR4_FRAMEWORK"
    private let redirectKey = "D3DMETAL_FRAMEWORK_PATH"

    private func run(_ path: String, _ args: [String]) throws {
        log("+ " + ([path] + args).joined(separator: " "))
        let result = runCommand(path, args)
        guard result.ok else { throw InstallFailure(result.output.isEmpty ? "\(path) failed" : result.output) }
    }

    private func probe(_ binary: URL, original: D3DMetal) throws {
        let staged = try D3DMetal(binary)
        try staged.verifyBackup(original)
        for slice in staged.slices {
            if slice.architecture == "x86_64" && !intelAvailable {
                log("Skipping Intel load test because Rosetta is unavailable.")
                continue
            }
            try run("/usr/bin/arch", ["-" + slice.architecture, tools.appendingPathComponent("dlopen_test").path,
                                      binary.path, "--require-hook"])
        }
    }

    private func install(_ app: URL, panel: Bool, staging: URL, changes: Changes) throws -> [String:String] {
        guard let framework = SystemCheck.d3dmetal(in: app) else { throw InstallFailure("D3DMetal not found in \(app.path)") }
        let shared = framework.deletingLastPathComponent().appendingPathComponent("libd3dshared.dylib")
        let loader = try D3DMetal(shared)
        let redirectSlices = loader.slices.filter {
            loader.bytes.range(of: Data(redirectKey.utf8), in: $0.range) != nil
        }
        let redirect = redirectSlices.count == loader.slices.count
        guard redirect || redirectSlices.isEmpty else {
            throw InstallFailure("CrossOver architectures disagree on D3DMetal redirection. No changes made.")
        }
        let relative = "Versions/A/D3DMetal"
        let binary = framework.appendingPathComponent(relative)
        let backup = binary.appendingPathExtension("fsr4-original")
        let library = binary.deletingLastPathComponent().appendingPathComponent(hook)
        let current = try D3DMetal(binary)
        log("Selected \(binary.path) (\(current.architectures))")
        guard Set(current.slices.map(\.architecture)) == Set(loader.slices.map(\.architecture)) else {
            throw InstallFailure("Architecture mismatch between D3DMetal (\(current.architectures)) and libd3dshared (\(loader.architectures)).")
        }
        let patched = current.patched
        guard !patched || fm.fileExists(atPath: backup.path) else { throw InstallFailure("Missing original D3DMetal backup. Reinstall CrossOver first.") }
        if !patched && !redirect && fm.fileExists(atPath: library.path) && !fm.fileExists(atPath: backup.path) {
            throw InstallFailure("An unknown hook is already installed. Check the CrossOver app before continuing.")
        }
        if !redirect {
            guard binary.resolvingSymlinksInPath() == binary.standardizedFileURL else { throw InstallFailure("Unexpected D3DMetal symlink.") }
            try FrameworkAccessError.check(binary.deletingLastPathComponent())
        }
        let copy = staging.appendingPathComponent("D3DMetal.framework")
        try fm.copyItem(at: framework, to: copy)
        let staged = copy.appendingPathComponent(relative)
        guard staged.resolvingSymlinksInPath().path == copy.resolvingSymlinksInPath().appendingPathComponent(relative).path,
              backup.resolvingSymlinksInPath().path == backup.path else {
            throw InstallFailure("Unexpected framework symlink.")
        }
        let stagedHook = staged.deletingLastPathComponent().appendingPathComponent(hook)
        for file in [staged, stagedHook, staged.appendingPathExtension("fsr4-original")] where fm.fileExists(atPath: file.path) {
            try fm.removeItem(at: file)
        }
        let original = try patched ? D3DMetal(backup) : current
        if patched { try current.verifyBackup(original) }
        try original.addingHook().write(to: staged)
        try fm.setAttributes([.posixPermissions: 0o755], ofItemAtPath: staged.path)
        try fm.copyItem(at: runtime.appendingPathComponent(hook).resolvingSymlinksInPath(), to: stagedHook)
        try run("/usr/bin/codesign", ["--force", "--sign", "-", "--timestamp=none", staged.path])
        // Verify the staged framework and universal library before touching
        // CrossOver. The in-place install only replaces the two binaries.
        for file in [staged, stagedHook] {
            try run("/usr/bin/codesign", ["--verify", "--strict", "--all-architectures", file.path])
        }
        let hookImage = try D3DMetal(stagedHook)
        let available = Set(hookImage.slices.map(\.architecture))
        guard current.slices.allSatisfy({ available.contains($0.architecture) }) else {
            throw InstallFailure("The bundled hook does not support D3DMetal (\(current.architectures)).")
        }
        try probe(staged, original: original)

        let files = staging.appendingPathComponent("BottleRuntime")
        try fm.createDirectory(at: files, withIntermediateDirectories: false)
        for name in ["build", "src", "third_party"] {
            try fm.copyItem(at: runtime.appendingPathComponent(name), to: files.appendingPathComponent(name))
        }
        guard fm.fileExists(atPath: files.appendingPathComponent("build/runtime-msl-v1").path) else {
            throw InstallFailure("Missing packaged Metal shaders.")
        }
        try changes.replace(assets, with: files)
        let panelName = "FSR4 Panel.app"
        try changes.replace(dist.appendingPathComponent(panelName), with: tools.appendingPathComponent(panelName))
        var settings = ["FSR4_ROOT": root.path, "FSR4_BOTTLE_ASSETS": assets.path,
                        "FSR4_GLOBAL_MODE": "1", "FSR4_REPLACE": "1", "FSR4_COMPILE": "0",
                        "FSR4_HOOK_LOG": dist.appendingPathComponent("hook.log").path, "D3DM_ENABLE_METALFX": "1"]
        if panel { settings["FSR4_PANEL"] = "1" }
        if redirect {
            // Bottles using different CrossOver builds must not overwrite one another.
            let build = SHA256.hash(data: original.bytes).map { String(format: "%02x", $0) }.joined()
            let target = dist.appendingPathComponent(build).appendingPathComponent("D3DMetal.framework")
            try changes.replace(target, with: copy)
            settings[redirectKey] = target.appendingPathComponent(relative).path
        } else {
            if !patched { try changes.replaceFrameworkFile(backup, with: binary) }
            try changes.replaceFrameworkFile(library, with: stagedHook)
            try changes.replaceFrameworkFile(binary, with: staged)
            guard fm.contentsEqual(atPath: staged.path, andPath: binary.path),
                  fm.contentsEqual(atPath: stagedHook.path, andPath: library.path) else {
                throw InstallFailure("Installed files differ from the verified copies.")
            }
            try probe(binary, original: original)
            settings[frameworkKey] = binary.path
        }
        return settings
    }

    private func restore(_ path: String, conf: URL, changes: Changes) throws {
        let binary = URL(fileURLWithPath: path).standardizedFileURL
        guard SystemCheck.d3dmetalPaths.contains(where: { binary.path.hasSuffix("/" + $0 + "/Versions/A/D3DMetal") }),
              binary.resolvingSymlinksInPath() == binary else { throw InstallFailure("Unexpected CrossOver framework path.") }
        guard fm.fileExists(atPath: path) else { return }
        let sibling = conf.deletingLastPathComponent().deletingLastPathComponent()
        for bottle in Bottles.list() + Bottles.list(in: sibling) where bottle.conf.resolvingSymlinksInPath() != conf {
            let other = try String(contentsOf: bottle.conf, encoding: .utf8)
            if Bottles.values(in: other)[frameworkKey] == path { return }
        }
        let backup = binary.appendingPathExtension("fsr4-original")
        let current = try D3DMetal(binary)
        guard current.patched else { return }
        guard backup.resolvingSymlinksInPath().path == backup.path else { throw InstallFailure("Unexpected backup symlink.") }
        guard fm.fileExists(atPath: backup.path) else { throw InstallFailure("Missing original D3DMetal backup.") }
        try current.verifyBackup(D3DMetal(backup))
        try FrameworkAccessError.check(binary.deletingLastPathComponent())
        try changes.replaceFrameworkFile(binary, with: backup)
        try changes.replaceFrameworkFile(backup, with: nil)
        try changes.replaceFrameworkFile(binary.deletingLastPathComponent().appendingPathComponent(hook), with: nil)
    }

    /// Whether the bottle still runs files from another version of this app.
    func isOutdated(_ bottle: Bottle) -> Bool {
        guard bottle.installed, let framework = bottle.framework else { return false }
        let installedHook = URL(fileURLWithPath: framework).deletingLastPathComponent().appendingPathComponent(hook)
        let bundledHook = runtime.appendingPathComponent(hook).resolvingSymlinksInPath()
        let panel = "FSR4 Panel.app/Contents/MacOS/FSR4 Panel"
        // Shader packs take 80 MB, so compare only their names and sizes.
        return !fm.contentsEqual(atPath: installedHook.path, andPath: bundledHook.path) ||
            !fm.contentsEqual(atPath: dist.appendingPathComponent(panel).path, andPath: tools.appendingPathComponent(panel).path) ||
            fileSizes(in: assets.appendingPathComponent("build")) != fileSizes(in: runtime.appendingPathComponent("build"))
    }

    private func fileSizes(in folder: URL) -> [String: Int] {
        guard let files = fm.enumerator(atPath: folder.path) else { return [:] }
        var sizes: [String: Int] = [:]
        for case let name as String in files where files.fileAttributes?[.type] as? FileAttributeType == .typeRegular {
            sizes[name] = files.fileAttributes?[.size] as? Int
        }
        return sizes
    }

    enum Operation: Sendable {
        case install(app: URL, panel: Bool)
        case restore
    }

    func execute(_ operation: Operation, bottle: URL) throws {
        let conf = bottle.resolvingSymlinksInPath()
        guard conf.lastPathComponent == "cxbottle.conf" else { throw InstallFailure("Expected cxbottle.conf") }
        // Serialize changes across the launcher and the standalone tool.
        try fm.createDirectory(at: dist, withIntermediateDirectories: true)
        let lock = open(dist.appendingPathComponent("install.lock").path, O_CREAT | O_RDWR | O_EXLOCK | O_NONBLOCK, 0o600)
        guard lock >= 0 else { throw InstallFailure("Could not lock the CrossOver installer. Check permissions or wait for another install.") }
        defer { close(lock) }
        let text = try String(contentsOf: conf, encoding: .utf8)
        let old = Bottles.values(in: text)
        let registry = dist.appendingPathComponent("bottles.json")
        var paths = Set<String>()
        if fm.fileExists(atPath: registry.path) {
            paths = try JSONDecoder().decode(Set<String>.self, from: Data(contentsOf: registry))
        }
        paths.remove(conf.path)
        let changes = Changes()
        var success = false
        defer { changes.finish(commit: success) }
        var values: [String:String] = [:]
        if case let .install(app, panel) = operation {
            let stage = fm.temporaryDirectory.appendingPathComponent(UUID().uuidString)
            try fm.createDirectory(at: stage, withIntermediateDirectories: true)
            defer { try? fm.removeItem(at: stage) }
            values = try install(app.resolvingSymlinksInPath(), panel: panel, staging: stage, changes: changes)
            let backups = dist.appendingPathComponent("backups")
            try fm.createDirectory(at: backups, withIntermediateDirectories: true)
            let backup = backups.appendingPathComponent(conf.deletingLastPathComponent().lastPathComponent + ".cxbottle.conf")
            if !fm.fileExists(atPath: backup.path) { try fm.copyItem(at: conf, to: backup) }
        }
        if let previous = old[frameworkKey], previous != values[frameworkKey] {
            // Manually added bottles may live outside the configured search paths.
            let shared = try paths.contains { path in
                guard fm.fileExists(atPath: path) else { return false }
                let other = try String(contentsOfFile: path, encoding: .utf8)
                return Bottles.values(in: other)[frameworkKey] == previous
            }
            if !shared { try restore(previous, conf: conf, changes: changes) }
        }
        if values[frameworkKey] != nil { paths.insert(conf.path) }
        let updated = Bottles.updating(text, with: values)
        guard try String(contentsOf: conf, encoding: .utf8) == text else { throw InstallFailure("Bottle changed during installation. Try again.") }
        let temp = fm.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? fm.removeItem(at: temp) }
        try JSONEncoder().encode(paths.sorted()).write(to: temp)
        try changes.replace(registry, with: temp)
        try updated.write(to: conf, atomically: true, encoding: .utf8)
        success = true
    }
}
