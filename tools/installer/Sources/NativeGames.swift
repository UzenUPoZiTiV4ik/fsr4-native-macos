import Foundation

struct NativeGame: Identifiable, Sendable {
    let app: URL
    let executable: URL
    let steamID: String?
    let signing: GameSigning
    let temporal: Bool
    let suggested: Bool
    var id: String { app.path }
    var name: String { app.deletingPathExtension().lastPathComponent }
}

enum NativeGames {
    static let steam = FileManager.default.homeDirectoryForCurrentUser
        .appendingPathComponent("Library/Application Support/Steam/steamapps")
    static let standard = [URL(fileURLWithPath: "/Applications"),
                           FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent("Applications")]
    static let folderKey = "NativeGameFolders"
    static let savedKey = "NativeGamePaths"

    // Read installed Steam manifests only. Ignore Windows executables and
    // Steam's shortcut apps in ~/Applications, which have no game renderer.
    private static func fields(_ file: URL, _ key: String) -> [String] {
        guard let text = try? String(contentsOf: file, encoding: .utf8) else { return [] }
        let pattern = #""([a-zA-Z0-9_]+)"\s*"((?:\\.|[^"\\])*)""#
        let regex = try! NSRegularExpression(pattern: pattern)
        return regex.matches(in: text, range: NSRange(text.startIndex..., in: text)).compactMap { match in
            guard let k = Range(match.range(at: 1), in: text), text[k].lowercased() == key,
                  let v = Range(match.range(at: 2), in: text) else { return nil }
            return String(text[v]).replacingOccurrences(of: #"\\"#, with: #"\"#)
        }
    }

    private static func children(_ directory: URL) -> [URL] {
        (try? FileManager.default.contentsOfDirectory(at: directory, includingPropertiesForKeys: [.isDirectoryKey, .isSymbolicLinkKey],
                                                      options: .skipsHiddenFiles)) ?? []
    }

    private static func apps(in directory: URL, depth: Int) -> [URL] {
        var result: [URL] = []
        for item in children(directory) {
            if item.pathExtension.lowercased() == "app" { result.append(item); continue }
            guard depth > 0, let values = try? item.resourceValues(forKeys: [.isDirectoryKey, .isSymbolicLinkKey]),
                  values.isDirectory == true, values.isSymbolicLink != true else { continue }
            result += apps(in: item, depth: depth - 1)
        }
        return result
    }

    // Steam records per-game tool overrides in the client config, including
    // games installed on other volumes. A Mac bundle can outlive a depot switch.
    static func compatibilityIDs(_ steam: URL) -> Set<String>? {
        compatibilityTools(steam).map { Set($0.keys).subtracting(["0"]) }
    }

    static func compatibilityTools(_ steam: URL) -> [String: String]? {
        let config = steam.deletingLastPathComponent().appendingPathComponent("config/config.vdf")
        guard FileManager.default.fileExists(atPath: config.path) else { return [:] }
        guard let text = try? String(contentsOf: config, encoding: .utf8) else { return nil }
        let tokens = try! NSRegularExpression(pattern: #"//[^\r\n]*|"((?:\\.|[^"\\])*)"|[{}]"#)
        var stack: [String] = []
        var key: String?
        var ids = [String: String]()
        for token in tokens.matches(in: text, range: NSRange(text.startIndex..., in: text)) {
            if let range = Range(token.range(at: 1), in: text) {
                let value = String(text[range])
                if let field = key {
                    if stack.count >= 2, stack[stack.count - 2].lowercased() == "compattoolmapping",
                       let id = stack.last, UInt32(id) != nil, field.lowercased() == "name",
                       !value.isEmpty {
                        ids[id] = value.lowercased()
                    }
                    key = nil
                } else {
                    key = value
                }
            } else if let range = Range(token.range, in: text) {
                switch text[range] {
                case "{":
                    guard let section = key else { return nil }
                    stack.append(section)
                    key = nil
                case "}":
                    guard key == nil, stack.popLast() != nil else { return nil }
                default: continue // comment
                }
            }
        }
        return stack.isEmpty && key == nil ? ids : nil
    }

    static func steamApps(_ steam: URL) -> [URL: String] {
        var result = [URL: String]()
        for (id, _, install) in installations(steam) {
            for app in apps(in: install, depth: 2) { result[app.resolvingSymlinksInPath()] = id }
        }
        return result
    }

    static func isNotProtonTool(_ name: String) -> Bool {
        let id = name.lowercased()
        return id == "notproton" || id.hasPrefix("notproton_") || id.hasPrefix("notproton-")
    }

    // Only Super Resolution is relevant here. DLSS-G and Ray Reconstruction ship separate DLLs.
    private static func detectsDLSS(in folder: URL) -> Bool {
        guard let files = FileManager.default.enumerator(at: folder, includingPropertiesForKeys: [.isRegularFileKey],
                                                        options: [.skipsHiddenFiles, .skipsPackageDescendants],
                                                        errorHandler: { _, _ in true }) else { return false }
        for case let file as URL in files where file.lastPathComponent.lowercased() == "nvngx_dlss.dll" {
            if (try? file.resourceValues(forKeys: [.isRegularFileKey]).isRegularFile) == true { return true }
        }
        return false
    }

    // Broad user directories could trigger deep, unrelated walks if a shortcut has no subfolder.
    private static func shouldScanForDLSS(_ folder: URL) -> Bool {
        let path = folder.resolvingSymlinksInPath().standardizedFileURL.path
        let home = FileManager.default.homeDirectoryForCurrentUser.resolvingSymlinksInPath().standardizedFileURL.path
        let broad = Set(["/", "/Applications", "/Users", "/Volumes", home] +
                        ["Desktop", "Documents", "Downloads"].map { home + "/" + $0 })
        return !broad.contains(path) && folder.pathComponents.count > 2 && folder.deletingLastPathComponent().path != "/Volumes"
    }

    private static func unquotePath(_ value: String) -> String {
        let trimmed = value.trimmingCharacters(in: .whitespacesAndNewlines)
        guard trimmed.hasPrefix("\"") else { return trimmed }
        let rest = trimmed.dropFirst()
        if let end = rest.firstIndex(of: "\"") { return String(rest[..<end]) }
        return String(rest)
    }

    // Steam shortcut support adapted from ANKITRA-J's OmniScale PR #3
    // (https://github.com/mfxswitch/omniscale/pull/3, MIT).
    private struct BinaryVDF {
        let data: Data
        var offset = 0

        mutating func byte() -> UInt8? {
            guard offset < data.count else { return nil }
            defer { offset += 1 }
            return data[offset]
        }

        mutating func uint32() -> UInt32? {
            guard offset <= data.count - 4 else { return nil }
            let value = (0..<4).reduce(UInt32(0)) { acc, index in
                acc | (UInt32(data[offset + index]) << (index * 8))
            }
            offset += 4
            return value
        }

        mutating func skip(_ count: Int) -> Bool {
            guard count >= 0, offset <= data.count - count else { return false }
            offset += count
            return true
        }

        mutating func cstring() -> String? {
            guard let end = data[offset...].firstIndex(of: 0) else { return nil }
            let text = String(decoding: data[offset..<end], as: UTF8.self)
            offset = end + 1
            return text
        }

        mutating func skipWideCString() -> Bool {
            while offset <= data.count - 2 {
                let zero = data[offset] == 0 && data[offset + 1] == 0
                offset += 2
                if zero { return true }
            }
            return false
        }

        mutating func skipValue(type: UInt8, depth: Int) -> Bool {
            switch type {
            case 0x00:
                return readMap(depth: depth + 1) { childType, _, reader in
                    reader.skipValue(type: childType, depth: depth + 1)
                }
            case 0x01:
                return cstring() != nil
            case 0x02, 0x03, 0x04, 0x06:
                return skip(4)
            case 0x07, 0x0A:
                return skip(8)
            case 0x05:
                return skipWideCString()
            default:
                return false
            }
        }

        mutating func readMap(depth: Int = 0, onField: (UInt8, String, inout BinaryVDF) -> Bool) -> Bool {
            guard depth < 16 else { return false }
            while let type = byte() {
                if type == 0x08 { return true }
                guard let key = cstring() else { return false }
                if !onField(type, key, &self) { return false }
            }
            return false
        }
    }

    private static func resolvedShortcut(id: UInt32, appName: String, exe: String) -> (String, String, URL)? {
        let exePath = unquotePath(exe)
        guard exePath.hasPrefix("/"), exePath.lowercased().hasSuffix(".exe") else { return nil }
        let executable = URL(fileURLWithPath: exePath).standardizedFileURL
        var isDirectory: ObjCBool = false
        guard FileManager.default.fileExists(atPath: executable.path, isDirectory: &isDirectory),
              !isDirectory.boolValue else { return nil }
        // StartDir is a working directory and may point outside the game.
        let installation = executable.deletingLastPathComponent()
        let trimmedName = appName.trimmingCharacters(in: .whitespacesAndNewlines)
        let name = trimmedName.isEmpty ? executable.deletingPathExtension().lastPathComponent : trimmedName
        return (String(id), name, installation)
    }

    private static func parseShortcuts(in file: URL, matchingIDs: Set<String>) -> [(String, String, URL)] {
        guard let data = try? Data(contentsOf: file), !data.isEmpty else { return [] }
        var reader = BinaryVDF(data: data)
        var result = [(String, String, URL)]()
        _ = reader.readMap { topType, topKey, top in
            guard topType == 0x00, topKey.lowercased() == "shortcuts" else {
                return top.skipValue(type: topType, depth: 0)
            }
            return top.readMap(depth: 1) { entryType, _, list in
                guard entryType == 0x00 else { return list.skipValue(type: entryType, depth: 1) }
                var appID: UInt32 = 0
                var appName = ""
                var exeRaw = ""
                let ok = list.readMap(depth: 2) { type, key, entry in
                    switch (type, key.lowercased()) {
                    case (0x02, "appid"):
                        guard let value = entry.uint32() else { return false }
                        appID = value
                        return true
                    case (0x01, "appname"):
                        guard let value = entry.cstring() else { return false }
                        appName = value
                        return true
                    case (0x01, "exe"):
                        guard let value = entry.cstring() else { return false }
                        exeRaw = value
                        return true
                    default:
                        return entry.skipValue(type: type, depth: 2)
                    }
                }
                guard ok, appID != 0, matchingIDs.contains(String(appID)),
                      let shortcut = resolvedShortcut(id: appID, appName: appName, exe: exeRaw) else {
                    return ok
                }
                result.append(shortcut)
                return true
            }
        }
        return result
    }

    private static func shortcuts(_ steam: URL, matchingIDs: Set<String>) -> [(String, String, URL)] {
        let userdata = steam.deletingLastPathComponent().appendingPathComponent("userdata")
        return children(userdata).flatMap { user -> [(String, String, URL)] in
            guard UInt64(user.lastPathComponent) != nil else { return [] }
            return parseShortcuts(in: user.appendingPathComponent("config/shortcuts.vdf"), matchingIDs: matchingIDs)
        }
    }

    // A global runner also applies to a library containing native Mac games.
    // Only infer Windows when the installed files support that conclusion.
    private static func hasWindowsGame(in install: URL) -> Bool {
        guard apps(in: install, depth: 2).isEmpty,
              let files = FileManager.default.enumerator(
                  at: install, includingPropertiesForKeys: [.isRegularFileKey, .isSymbolicLinkKey],
                  options: [.skipsHiddenFiles, .skipsPackageDescendants],
                  errorHandler: { _, _ in true }
              ) else { return false }

        let supportFolders: Set<String> = ["_commonredist", "redist", "redistributables", "directx", "vcredist",
                                           "prereqsetup", "prerequisites", "easyanticheat", "battleye", "installers"]
        let helpers = ["setup", "install", "unins", "dxsetup", "vcredist", "vc_redist", "ueprereq",
                       "ue4prereq", "crashreport", "crashpad", "unitycrashhandler", "easyanticheat_setup",
                       "steamservice", "steamwebhelper", "dotnetfx", "oalinst", "eosoverlayrenderer"]
        for case let file as URL in files {
            let name = file.lastPathComponent.lowercased()
            if supportFolders.contains(name) || name.hasSuffix(".app") {
                files.skipDescendants()
                continue
            }
            guard name.hasSuffix(".exe"), !helpers.contains(where: name.hasPrefix),
                  let values = try? file.resourceValues(forKeys: [.isRegularFileKey, .isSymbolicLinkKey]),
                  values.isRegularFile == true, values.isSymbolicLink != true else { continue }
            return true
        }
        return false
    }

    // NotProton runs Windows-only games with its own runner when Steam has no
    // mapping for them. That default never reaches config.vdf.
    private static func hasNotProtonRunner(_ steam: URL) -> Bool {
        let tools = steam.deletingLastPathComponent().appendingPathComponent("compatibilitytools.d")
        return children(tools).contains { tool in
            isNotProtonTool(tool.lastPathComponent.lowercased()) &&
                FileManager.default.fileExists(atPath: tool.appendingPathComponent("compatibilitytool.vdf").path)
        }
    }

    static func notProtonGames(_ steam: URL = steam, scanForDLSS: Bool = true, onlyID: String? = nil) -> [NotProtonGame] {
        guard let tools = compatibilityTools(steam) else { return [] }
        let defaultTool = tools["0"] ?? (hasNotProtonRunner(steam) ? "notproton" : nil)
        var seen = Set<String>()
        let steamGames = installations(steam).compactMap { id, file, install -> NotProtonGame? in
            guard id != "0", onlyID == nil || onlyID == id, !seen.contains(id),
                  let tool = tools[id] ?? defaultTool, isNotProtonTool(tool),
                  FileManager.default.fileExists(atPath: install.path) else { return nil }

            // An explicit choice wins even if a stale Mac bundle remains.
            if tools[id] == nil && !hasWindowsGame(in: install) { return nil }
            seen.insert(id)
            return NotProtonGame(id: id, name: fields(file, "name").first ?? install.lastPathComponent,
                                 installation: install, dlssDetected: scanForDLSS && detectsDLSS(in: install))
        }

        // Steam's default tool is not a clear choice for a program added by hand.
        // List a shortcut only when the user picked NotProton for it.
        let mappedIDs = Set(tools.filter { id, tool in
            id != "0" && (onlyID == nil || onlyID == id) && isNotProtonTool(tool)
        }.keys)
        let shortcutGames = (mappedIDs.isEmpty ? [] : shortcuts(steam, matchingIDs: mappedIDs))
            .compactMap { id, name, folder -> NotProtonGame? in
                // Two Steam accounts can hold the same shortcut.
                guard seen.insert(id).inserted else { return nil }
                let hasDLSS = scanForDLSS && shouldScanForDLSS(folder) && detectsDLSS(in: folder)
                return NotProtonGame(id: id, name: name, installation: folder, dlssDetected: hasDLSS, isShortcut: true)
            }
        return (steamGames + shortcutGames).sorted { $0.name.localizedStandardCompare($1.name) == .orderedAscending }
    }

    private static func installations(_ steam: URL) -> [(String, URL, URL)] {
        var libraries = Set([steam.standardizedFileURL])
        for path in fields(steam.appendingPathComponent("libraryfolders.vdf"), "path") where path.hasPrefix("/") {
            libraries.insert(URL(fileURLWithPath: path).appendingPathComponent("steamapps").standardizedFileURL)
        }
        var result = [(String, URL, URL)]()
        for library in libraries {
            for file in children(library) where file.lastPathComponent.hasPrefix("appmanifest_") && file.pathExtension == "acf" {
                let id = String(file.deletingPathExtension().lastPathComponent.dropFirst("appmanifest_".count))
                guard UInt32(id) != nil, let folder = fields(file, "installdir").first,
                      !folder.isEmpty, !folder.contains("/"), folder != ".", folder != ".." else { continue }
                let install = library.appendingPathComponent("common").appendingPathComponent(folder)
                result.append((id, file, install))
            }
        }
        return result
    }

    static func referencesTemporal(_ file: URL) -> Bool {
        guard let data = try? Data(contentsOf: file, options: .alwaysMapped) else { return false }
        return data.range(of: Data("newTemporalScalerWithDevice:".utf8)) != nil ||
               data.range(of: Data("MTLFXTemporalScalerDescriptor".utf8)) != nil
    }

    private static func temporal(in app: URL, executable: URL) -> Bool {
        if referencesTemporal(executable) { return true }
        // Engines often link MetalFX in a framework or a renderer plugin.
        for folder in ["Frameworks", "PlugIns", "MacOS"] {
            let root = app.appendingPathComponent("Contents").appendingPathComponent(folder)
            guard let files = FileManager.default.enumerator(at: root, includingPropertiesForKeys: [.isRegularFileKey],
                                                             options: [.skipsHiddenFiles]) else { continue }
            for case let file as URL in files where file != executable {
                if file.pathExtension == "app" { files.skipDescendants(); continue }
                guard file.pathExtension == "dylib" || file.pathExtension == "bundle" || file.pathExtension.isEmpty,
                      (try? file.resourceValues(forKeys: [.isRegularFileKey]).isRegularFile) == true,
                      file.pathExtension == "dylib" || FileManager.default.isExecutableFile(atPath: file.path) else { continue }
                if referencesTemporal(file) { return true }
            }
        }
        return false
    }

    static func scan(roots: [URL] = standard, steamRoot: URL = steam, added: [String] = [], folders: [String] = []) -> [NativeGame] {
        let steamGames = steamApps(steamRoot)
        let excluded = compatibilityIDs(steamRoot)
        let manual = Set(added.map { URL(fileURLWithPath: $0).resolvingSymlinksInPath() })
        let folderApps = Set(folders.flatMap { apps(in: URL(fileURLWithPath: $0), depth: 2) }
            .map { $0.resolvingSymlinksInPath() })
        var candidates = Set(steamGames.keys).union(manual).union(folderApps)
        for root in roots {
            for app in apps(in: root, depth: 1) { candidates.insert(app.resolvingSymlinksInPath()) }
        }
        return candidates.compactMap { app -> NativeGame? in
            guard let bundle = Bundle(url: app), let exe = bundle.executableURL,
                  FileManager.default.isExecutableFile(atPath: exe.path),
                  bundle.executableArchitectures?.contains(NSNumber(value: NSBundleExecutableArchitectureARM64)) == true
            else { return nil }
            let category = bundle.object(forInfoDictionaryKey: "LSApplicationCategoryType") as? String ?? ""
            let steamID = steamGames[app]
            if let steamID, excluded?.contains(steamID) != false { return nil }
            let known = steamID != nil || manual.contains(app) || category.hasSuffix("-games") || category == "public.app-category.games"
            if !known && !folderApps.contains(app) {
                // Uncategorized games may still import the framework in their Mach-O load commands.
                guard let file = try? FileHandle(forReadingFrom: exe) else { return nil }
                defer { try? file.close() }
                guard let head = try? file.read(upToCount: 65536),
                      head.range(of: Data("MetalFX.framework".utf8)) != nil else { return nil }
            }
            let detected = temporal(in: app, executable: exe)
            guard detected || known else { return nil }
            return NativeGame(app: app, executable: exe, steamID: steamID, signing: GameSigning.inspect(exe),
                              temporal: detected, suggested: manual.contains(app) || ((known || folderApps.contains(app)) && detected))
        }.sorted { $0.name.localizedStandardCompare($1.name) == .orderedAscending }
    }
}
