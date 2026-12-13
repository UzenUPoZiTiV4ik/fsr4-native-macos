// SPDX-License-Identifier: MIT
// Shared by the launcher and the standalone CrossOver release. No developer tools at install time.
import Foundation
import Darwin

struct InstallFailure: LocalizedError {
    let errorDescription: String?
    init(_ message: String) { errorDescription = message }
}

// Stage every replacement next to its destination. Keep the previous file until
// the loader probe and bottle write succeed, including on a shared-hook update.
final class Changes {
    let fm = FileManager.default
    private var undo: [() -> Void] = []
    private var garbage: [URL] = []

    func finish(commit: Bool) {
        if !commit { for revert in undo.reversed() { revert() } }
        if commit { for url in garbage { try? fm.removeItem(at: url) } }
    }

    func replace(_ destination: URL, with source: URL?) throws {
        let parent = destination.deletingLastPathComponent()
        try fm.createDirectory(at: parent, withIntermediateDirectories: true)
        let temp = parent.appendingPathComponent(".fsr4-" + UUID().uuidString)
        if let source { try fm.copyItem(at: source, to: temp) }
        let exists = fm.fileExists(atPath: destination.path)
        if exists && source != nil {
            guard renamex_np(temp.path, destination.path, UInt32(RENAME_SWAP)) == 0 else {
                try? fm.removeItem(at: temp)
                throw InstallFailure("Could not replace \(destination.path). Check App Management permissions.")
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

@main
struct BottleTool {
    static let hook = "libfsr4hook.dylib"
    static let load = Data("@loader_path/libfsr4hook.dylib".utf8)
    static var fm: FileManager { .default }
    static let root = Payload.installRoot.resolvingSymlinksInPath()
    static let dist = root.appendingPathComponent("dist/crossover")
    static let tools = URL(fileURLWithPath: CommandLine.arguments[0]).resolvingSymlinksInPath().deletingLastPathComponent()
    static let runtime = tools.deletingLastPathComponent().appendingPathComponent("NativeRuntime")
    static let assets = root.appendingPathComponent("BottleRuntime")
    static let frameworkKey = "FSR4_FRAMEWORK"
    static let redirectKey = "D3DMETAL_FRAMEWORK_PATH"

    static func run(_ path: String, _ args: [String]) throws {
        print("+ " + ([path] + args).joined(separator: " "))
        fflush(nil)
        let result = runCommand(path, args)
        guard result.ok else { throw InstallFailure(result.output.isEmpty ? "\(path) failed" : result.output) }
    }

    // Same loader contract as crossover_fsr4.py. Only edit a private staging copy.
    static func patch(_ url: URL) throws {
        var bytes = try Data(contentsOf: url)
        let invalid = InstallFailure("Unsupported D3DMetal layout. No changes made.")
        func word(_ offset: Int) throws -> Int {
            guard offset >= 0, offset + 4 <= bytes.count else { throw invalid }
            return bytes.withUnsafeBytes { Int($0.loadUnaligned(fromByteOffset: offset, as: UInt32.self)) }
        }
        guard try word(0) == 0xfeedfacf, try word(4) == 0x01000007, bytes.range(of: load) == nil else { throw invalid }
        let count = try word(16), size = try word(20), end = 32 + size
        var cursor = 32, text = 0
        for _ in 0..<count {
            let cmd = try word(cursor), length = try word(cursor + 4)
            guard length >= 8, cursor + length <= end, end <= bytes.count else { throw invalid }
            if cmd == 0x19 {
                let n = try word(cursor + 64)
                guard 72 + 80 * n <= length else { throw invalid }
                for i in 0..<n {
                    let section = cursor + 72 + i * 80
                    if bytes[section..<(section+7)].elementsEqual("__text\0".utf8) { text = try word(section + 48) }
                }
            }
            cursor += length
        }
        let length = (24 + load.count + 8) & ~7
        guard cursor == end, end + length <= text, text <= bytes.count,
              bytes[end..<(end + length)].allSatisfy({ $0 == 0 }) else { throw invalid }
        func put(_ offset: Int, _ value: Int) {
            withUnsafeBytes(of: UInt32(value).littleEndian) { bytes.replaceSubrange(offset..<(offset+4), with: $0) }
        }
        put(16, count + 1)
        put(20, size + length)
        for (i, value) in [12, length, 24, 0, 65536, 65536].enumerated() { put(end + i * 4, value) }
        bytes.replaceSubrange((end + 24)..<(end + 24 + load.count), with: load)
        try bytes.write(to: url)
        try run("/usr/bin/codesign", ["--force", "--sign", "-", "--timestamp=none", url.path])
    }

    static func probe(_ binary: URL) throws {
        try run(tools.appendingPathComponent("dlopen_test").path, [binary.path, "--require-hook"])
    }

    static func install(_ app: URL, panel: Bool, staging: URL, changes: Changes) throws -> [String:String] {
        guard let framework = SystemCheck.d3dmetal(in: app) else { throw InstallFailure("D3DMetal not found in \(app.path)") }
        let shared = framework.deletingLastPathComponent().appendingPathComponent("libd3dshared.dylib")
        let redirect = try Data(contentsOf: shared).range(of: Data(redirectKey.utf8)) != nil
        let relative = "Versions/A/D3DMetal"
        let binary = framework.appendingPathComponent(relative)
        let backup = binary.appendingPathExtension("fsr4-original")
        let library = binary.deletingLastPathComponent().appendingPathComponent(hook)
        let patched = try Data(contentsOf: binary).range(of: load) != nil
        guard !patched || fm.fileExists(atPath: backup.path) else { throw InstallFailure("Missing original D3DMetal backup. Reinstall CrossOver first.") }
        if !patched && !redirect && fm.fileExists(atPath: library.path) && !fm.fileExists(atPath: backup.path) {
            throw InstallFailure("An unknown hook is already installed. Check the CrossOver app before continuing.")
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
        try fm.copyItem(at: patched ? backup : binary, to: staged)
        try fm.copyItem(at: runtime.appendingPathComponent(hook), to: stagedHook)
        try patch(staged)
        try probe(staged)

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
            let target = dist.appendingPathComponent("D3DMetal.framework")
            try changes.replace(target, with: copy)
            settings[redirectKey] = target.appendingPathComponent(relative).path
        } else {
            guard binary.resolvingSymlinksInPath() == binary.standardizedFileURL else { throw InstallFailure("Unexpected D3DMetal symlink.") }
            if !patched { try changes.replace(backup, with: binary) }
            try changes.replace(library, with: stagedHook)
            try changes.replace(binary, with: staged)
            try probe(binary)
            settings[frameworkKey] = binary.path
        }
        return settings
    }

    static func restore(_ path: String, conf: URL, changes: Changes) throws {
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
        guard try Data(contentsOf: binary).range(of: load) != nil else { return }
        guard backup.resolvingSymlinksInPath().path == backup.path else { throw InstallFailure("Unexpected backup symlink.") }
        guard fm.fileExists(atPath: backup.path) else { throw InstallFailure("Missing original D3DMetal backup.") }
        try changes.replace(binary, with: backup)
        try changes.replace(backup, with: nil)
        try changes.replace(binary.deletingLastPathComponent().appendingPathComponent(hook), with: nil)
    }

    static func execute() throws {
        let args = CommandLine.arguments
        func option(_ flag: String) -> String? {
            guard let index = args.firstIndex(of: flag), index+1 < args.count else { return nil }
            return args[index+1]
        }
        guard args.count > 1, ["install","restore"].contains(args[1]), let path = option("--bottle") else {
            throw InstallFailure("Usage: fsr4-bottle install|restore --bottle /path/to/cxbottle.conf [--crossover /path/to/CrossOver.app] [--panel]")
        }
        let conf = URL(fileURLWithPath: path).resolvingSymlinksInPath()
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
        if args[1] == "install" {
            let stage = fm.temporaryDirectory.appendingPathComponent(UUID().uuidString)
            try fm.createDirectory(at: stage, withIntermediateDirectories: true)
            defer { try? fm.removeItem(at: stage) }
            let app = option("--crossover").map { URL(fileURLWithPath: $0) } ?? SystemCheck.checkCrossOver().location
            guard let app else { throw InstallFailure("Choose a CrossOver app.") }
            values = try install(app.resolvingSymlinksInPath(), panel: args.contains("--panel"), staging: stage, changes: changes)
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

    static func main() {
        do { try execute() }
        catch { print("CrossOver: \(error.localizedDescription)"); exit(1) }
    }
}
