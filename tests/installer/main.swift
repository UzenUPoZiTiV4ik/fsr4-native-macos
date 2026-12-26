// Tests for the installer app's non-UI code: make test-installer
import CryptoKit
import Darwin
import Foundation

var failures = 0

@MainActor
func check(_ condition: Bool, _ message: String, line: Int = #line) {
    if !condition {
        failures += 1
        print("FAIL line \(line): \(message)")
    }
}

func temporaryDirectory() -> URL {
    let url = FileManager.default.temporaryDirectory.appendingPathComponent("fsr4-installer-test-\(UUID().uuidString)")
    try! FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
    return url
}

func write(_ text: String, _ url: URL) {
    try! FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
    try! text.write(to: url, atomically: true, encoding: .utf8)
}

func exists(_ url: URL) -> Bool { FileManager.default.fileExists(atPath: url.path) }

/// Runs the main run loop until `done` or the timeout.
func wait(_ seconds: Double, until done: () -> Bool) {
    let deadline = Date().addingTimeInterval(seconds)
    while !done() && Date() < deadline { RunLoop.main.run(until: Date().addingTimeInterval(0.02)) }
}

let scratch = temporaryDirectory()
defer { try? FileManager.default.removeItem(at: scratch) }

// MARK: cxbottle.conf parsing

do {
    let text = """
    [EnvironmentVariables]
    ;; "FSR4_PROFILE" = "commented"
      "D3DMETAL_FRAMEWORK_PATH" = "/Users/me/Application Support/x/D3DMetal"
    "FSR4_PROFILE" = "lossy"
    "FSR4_PROFILE" = "exact-fast"
    "WINEDLLOVERRIDES" = "a=b;c=n"
    "Broken" = unquoted
    """
    let values = Bottles.values(in: text)
    check(values["D3DMETAL_FRAMEWORK_PATH"] == "/Users/me/Application Support/x/D3DMetal", "path with spaces")
    check(values["FSR4_PROFILE"] == "exact-fast", "last occurrence wins")
    check(values["WINEDLLOVERRIDES"] == "a=b;c=n", "value containing '='")
    check(values["Broken"] == nil, "unquoted value is ignored")
    check(values.count == 3, "commented key is ignored: \(values)")
}

do {
    let bottles = scratch.appendingPathComponent("Bottles")
    write("\"FSR4_PANEL\" = \"0\"\n", bottles.appendingPathComponent("steam/cxbottle.conf"))
    write("""
    ;; fsr4-mac
    "D3DMETAL_FRAMEWORK_PATH" = "/x/D3DMetal"
    "FSR4_ROOT" = "/x"
    "FSR4_PROFILE" = "exact-fast"
    "FSR4_PANEL" = "1"
    """, bottles.appendingPathComponent("Игры/cxbottle.conf"))
    write("not a bottle", bottles.appendingPathComponent("Other/readme.txt"))
    let list = Bottles.list(in: bottles)
    check(Set(list.map(\.name)) == ["steam", "Игры"], "folders without cxbottle.conf skipped: \(list.map(\.name))")
    check(list.map(\.name) == list.map(\.name).sorted { $0.localizedStandardCompare($1) == .orderedAscending }, "sorted")
    let steam = list.first { $0.name == "steam" }
    check(steam?.installed == false && steam?.panel == false, "plain bottle")
    let games = list.first { $0.name == "Игры" }
    check(games?.installed == true && games?.root == "/x" && games?.profile == "exact-fast" && games?.panel == true,
          "installed bottle: \(String(describing: games))")
    let modern = scratch.appendingPathComponent("Modern/cxbottle.conf")
    write("""
    "FSR4_FRAMEWORK" = "/Applications/CrossOver.app/Contents/SharedSupport/CrossOver/lib64/apple_gptk/external/D3DMetal.framework/Versions/A/D3DMetal"
    "FSR4_ROOT" = "/x"
    "FSR4_PROFILE" = "int8-lite"
    """, modern)
    check(Bottles.bottle(conf: modern)?.installed == true, "CrossOver 26 FSR4_FRAMEWORK marks installed")
    check(Bottles.bottle(conf: bottles.appendingPathComponent("steam/cxbottle.conf"))?.installed == false,
          "plain bottle stays not installed")
}

// MARK: External bottle discovery (issue #11)

do {
    let base = scratch.appendingPathComponent("config/Bottles")
    let external = scratch.appendingPathComponent("External SSD/My Bottles")
    let other = scratch.appendingPathComponent("Other Bottles")
    let app = scratch.appendingPathComponent("Custom CrossOver.app")
    let userConfig = base.deletingLastPathComponent().appendingPathComponent("CrossOver.conf")
    write("[CrossOver]\n\"BottlePath\" = \"\(external.path)\"\n",
          app.appendingPathComponent("Contents/SharedSupport/CrossOver/etc/CrossOver.conf"))
    write("", external.appendingPathComponent("Steam/cxbottle.conf"))
    write("", other.appendingPathComponent("Steam/cxbottle.conf"))
    check(Bottles.searchDirectories(base: base, apps: [app], environment: [:]).map(\.path) == [external.path], "app-config external root")
    write("[Other]\n\"BottlePath\" = \"/ignored\"\n[CrossOver]\n;\"BottlePath\" = \"/ignored\"\n\"BottlePath\" = \"${TEST_ROOT}\" ; SSD\n", userConfig)
    check(Bottles.searchDirectories(base: base, apps: [app], environment: ["TEST_ROOT": other.path]).map(\.path) == [other.path], "user overrides app, expands path, ignores comments/other sections")
    check(Bottles.searchDirectories(base: base, apps: [app], environment: ["CX_BOTTLE_PATH": external.path]).map(\.path) == [external.path], "environment overrides BottlePath")
    write("[CrossOver]\n\"BottlePath\" = \"\"\n", userConfig)
    check(Bottles.searchDirectories(base: base, apps: [app], environment: [:]).map(\.path) == [base.path], "empty config restores default root")
    let roots = Bottles.searchDirectories(base: base, apps: [], environment: ["CX_BOTTLE_PATH": "\(external.path):\(other.path):\(external.path)"])
    check(roots.map(\.path) == [external.path, other.path], "multiple search roots deduplicated")
    let list = Bottles.list(in: roots)
    check(list.count == 2 && Set(list.map(\.id)).count == 2, "same bottle name has distinct config IDs")
    try! FileManager.default.createDirectory(at: base, withIntermediateDirectories: true)
    try! FileManager.default.createSymbolicLink(at: base.appendingPathComponent("Steam"), withDestinationURL: external.appendingPathComponent("Steam"))
    check(Bottles.list(in: [base, external]).count == 1, "external symlink is listed once")
}

do {
    let original = "[EnvironmentVariables]\r\n\"D3DM_ENABLE_METALFX\" = \"0\"\r\n[Other]\r\n\"FSR4_PANEL\" = \"0\"\r\n"
    let settings = ["FSR4_ROOT": "/tmp/\"Game\"\\Test", "FSR4_GLOBAL_MODE": "1"]
    let installed = Bottles.updating(original, with: settings)
    check(Bottles.values(in: installed)["FSR4_ROOT"] == settings["FSR4_ROOT"], "escaped root")
    check(Bottles.values(in: installed)["D3DM_ENABLE_METALFX"] == "1", "MetalFX enabled")
    check(Bottles.updating(installed, with: settings) == installed, "idempotent bottle update")
    check(Bottles.updating(installed, with: [:]) == original, "restore user fields")
    let stale = "[EnvironmentVariables]\n\"FSR4_PROFILE\" = \"lossy\"\n\"FSR4_PANEL\" = \"1\"\n"
    let migrated = Bottles.values(in: Bottles.updating(stale, with: settings))
    check(migrated["FSR4_PROFILE"] == nil && migrated["FSR4_PANEL"] == nil, "remove stale settings")
}

// MARK: Step names and requirements

check(InstallerModel.describe("codesign -f -s - /x/dist/crossover/D3DMetal.framework/Versions/A/D3DMetal") != nil, "D3DMetal step")
check(InstallerModel.describe("/x/CrossOver/dlopen_test D3DMetal --require-hook") != nil, "live test step")
check(InstallerModel.describe("unrelated") == nil, "unknown command has no step")

do {
    let fm = FileManager.default
    let directory = scratch.appendingPathComponent("read-only/Versions/A")
    try fm.createDirectory(at: directory, withIntermediateDirectories: true)
    try FrameworkAccessError.check(directory)
    let denied = NSError(domain: NSPOSIXErrorDomain, code: Int(EPERM))
    for failure in [CocoaError(.fileWriteNoPermission) as NSError, CocoaError(.fileReadNoPermission) as NSError,
                    denied, NSError(domain: NSCocoaErrorDomain, code: NSFileWriteUnknownError,
                                    userInfo: [NSUnderlyingErrorKey: NSError(domain: NSPOSIXErrorDomain, code: Int(EACCES))])] {
        do {
            try FrameworkAccessError.withGuidance(in: directory) { throw failure }
            check(false, "framework write failure ignored")
        } catch let denial as FrameworkAccessError {
            check(denial.directory == directory, "late permission error shows App Management guidance")
        }
    }
    do {
        try FrameworkAccessError.withGuidance(in: directory) { throw CocoaError(.fileWriteOutOfSpace) }
        check(false, "framework disk error ignored")
    } catch let error as CocoaError {
        check(error.code == .fileWriteOutOfSpace, "disk error preserved")
    }
    let files = try fm.contentsOfDirectory(atPath: directory.path)
    check(files.isEmpty, "framework permission check leaves no files")
    if geteuid() != 0 {
        try fm.setAttributes([.posixPermissions: 0o555], ofItemAtPath: directory.path)
        defer { try? fm.setAttributes([.posixPermissions: 0o755], ofItemAtPath: directory.path) }
        do {
            try FrameworkAccessError.check(directory)
            check(false, "read-only framework accepted")
        } catch let denial as FrameworkAccessError {
            check(denial.directory == directory && denial.localizedDescription.contains("App Management"), "actionable framework error")
        }
    }
}

// MARK: Finding CrossOver (issue #9: renamed copies in ~/Applications)

do {
    let system = scratch.appendingPathComponent("apps/system")
    let home = scratch.appendingPathComponent("apps/home")
    try! FileManager.default.createDirectory(at: system, withIntermediateDirectories: true)
    let patched = home.appendingPathComponent("CrossOver_patched.app")
    let dated = home.appendingPathComponent("CrossOver Preview-20261006.app")
    let nested = home.appendingPathComponent("Games/CrossOver.app")
    for app in [patched, dated, nested] {
        try! FileManager.default.createDirectory(at: app.appendingPathComponent(SystemCheck.crossoverMarker),
                                                 withIntermediateDirectories: true)
    }
    write("", home.appendingPathComponent("CrossOver/Game.app/Contents/Info.plist"))   // bottle launcher
    write("", home.appendingPathComponent("Steam.app/Contents/Info.plist"))
    try! FileManager.default.createDirectory(at: dated.appendingPathComponent(SystemCheck.d3dmetalPaths[0]),
                                             withIntermediateDirectories: true)
    try! FileManager.default.createDirectory(at: nested.appendingPathComponent(SystemCheck.d3dmetalPaths[1]),
                                             withIntermediateDirectories: true)
    let apps = SystemCheck.crossoverApps(in: [system, home])
    check(apps.map(\.lastPathComponent) == ["CrossOver Preview-20261006.app", "CrossOver_patched.app", "CrossOver.app"],
          "renamed copies found, launchers skipped: \(apps.map(\.path))")
    check(SystemCheck.d3dmetal(in: dated)?.path.hasSuffix("apple_gptk/external/D3DMetal.framework") == true, "GPTK 1 path")
    check(SystemCheck.d3dmetal(in: dated)?.path.contains("CrossOver/lib64/") == true, "CrossOver 26 lib64 path")
    check(SystemCheck.d3dmetal(in: nested)?.path.hasSuffix("apple_gptk3/external/D3DMetal.framework") == true, "GPTK 3 path")
    check(SystemCheck.d3dmetal(in: patched) == nil, "no D3DMetal")
    check(SystemCheck.d3dmetalPaths.count == 4, "lib64 and lib paths")
    let legacy = scratch.appendingPathComponent("apps/legacy/CrossOver_legacy.app")
    try! FileManager.default.createDirectory(at: legacy.appendingPathComponent(SystemCheck.crossoverMarker),
                                             withIntermediateDirectories: true)
    try! FileManager.default.createDirectory(at: legacy.appendingPathComponent(SystemCheck.d3dmetalPaths[2]),
                                             withIntermediateDirectories: true)
    check(SystemCheck.d3dmetal(in: legacy)?.path.contains("CrossOver/lib/") == true, "CrossOver 24/25 lib path")
    let standard = system.appendingPathComponent("CrossOver.app")
    try! FileManager.default.createDirectory(at: standard.appendingPathComponent(SystemCheck.crossoverMarker),
                                             withIntermediateDirectories: true)
    check(SystemCheck.crossoverApps(in: [system, home]).first?.path == standard.path, "standard name in /Applications first")
}

// MARK: Test-only CrossOver override (keeps the E2E run off /Applications)

do {
    let clone = scratch.appendingPathComponent("clone/CrossOver.app")
    try! FileManager.default.createDirectory(at: clone.appendingPathComponent(SystemCheck.crossoverMarker),
                                             withIntermediateDirectories: true)
    // Restore the inherited value: the E2E block below uses the same variable.
    let previous = ProcessInfo.processInfo.environment[SystemCheck.crossoverOverrideVariable]
    setenv(SystemCheck.crossoverOverrideVariable, clone.path, 1)
    defer {
        if let previous {
            setenv(SystemCheck.crossoverOverrideVariable, previous, 1)
        } else {
            unsetenv(SystemCheck.crossoverOverrideVariable)
        }
    }
    check(SystemCheck.crossoverOverride?.path == clone.path, "FSR4_INSTALLER_CROSSOVER selects a copy")
    check(SystemCheck.crossoverApps.map(\.path) == [clone.path], "test discovery is exclusive")
    check(!SystemCheck.checkCrossOver().ok, "incomplete test framework must not select a real app")
    setenv(SystemCheck.crossoverOverrideVariable, scratch.appendingPathComponent("missing.app").path, 1)
    check(SystemCheck.crossoverApps.isEmpty && !SystemCheck.checkCrossOver().ok, "invalid override fails closed")
}

do {
    let variable = "FSR4_INSTALLER_BOTTLES"
    let original = ProcessInfo.processInfo.environment[variable]
    defer {
        if let original { setenv(variable, original, 1) } else { unsetenv(variable) }
    }
    let directory = scratch.appendingPathComponent("install-check")
    let conf = directory.appendingPathComponent("Test/cxbottle.conf")
    write("[EnvironmentVariables]", conf)
    setenv(variable, directory.path, 1)
    let payload = BundledPayload(version: "test", tools: scratch)
    let discovery = InstallerModel(payload: payload) {
        [Requirement(kind: .crossover, title: "Missing", ok: false, detail: "Unavailable")]
    }
    discovery.refresh()
    wait(10) { !discovery.checking }
    check(discovery.requirements.isEmpty && discovery.canInstall, "discovery must not run install checks")
    discovery.install()
    wait(10) { !discovery.busy }
    check(discovery.requirements.first?.kind == .crossover && !discovery.requirementsMet,
          "show missing CrossOver only after Install")
    check(discovery.log.isEmpty && discovery.canInstall, "failed prerequisite blocks changes and permits retry")
}

let requirements = SystemCheck.bottleRequirements()
check(requirements.map(\.kind) == [.crossover], "requirement order")
for requirement in requirements {
    print("  \(requirement.ok ? "ok  " : "todo") \(requirement.title): \(requirement.detail)")
    check(requirement.ok || requirement.fix != nil,
          "\(requirement.title) offers a fix")
    if requirement.kind == .crossover {
        check(requirement.ok == (requirement.location.map { SystemCheck.d3dmetal(in: $0) != nil } ?? false),
              "CrossOver location: \(String(describing: requirement.location))")
    }
}
print("  chip: \(Chip.name), neural accelerators: \(Chip.hasNeuralAccelerators)")

// MARK: Signing preflight
do {
    let dyld = GameSigning.dyld, library = GameSigning.libraries
    check(GameSigning.evaluate(flags: [], entitlements: [:]) == .ordinary, "ordinary executable")
    check(GameSigning.evaluate(flags: .runtime, entitlements: [:]) ==
          .blocked(hardened: true, missing: [dyld, library]), "hardened without exceptions")
    check(GameSigning.evaluate(flags: .runtime, entitlements: [dyld: true]) ==
          .blocked(hardened: true, missing: [library]), "missing library validation exception")
    check(GameSigning.evaluate(flags: .runtime, entitlements: [dyld: false, library: true]) ==
          .blocked(hardened: true, missing: [dyld]), "disabled DYLD exception")
    check(GameSigning.evaluate(flags: .runtime, entitlements: [dyld: true, library: true]) ==
          .hardenedWithExceptions, "Steam-compatible hardened game")
    check(GameSigning.evaluate(flags: .libraryValidation, entitlements: [:]) ==
          .blocked(hardened: false, missing: [library]), "explicit library validation")
    check(GameSigning.inspect(scratch.appendingPathComponent("missing")) == .unknown, "unknown signature")
}

// MARK: Native discovery and launch settings
do {
    let steam = scratch.appendingPathComponent("client/steamapps")
    let other = scratch.appendingPathComponent("External Library")
    let apps = other.appendingPathComponent("steamapps/common/Example")
    let game = apps.appendingPathComponent("Example Game.app")
    write(#""libraryfolders" { "1" { "path" "\#(other.path)" } }"#, steam.appendingPathComponent("libraryfolders.vdf"))
    write(#""AppState" { "installdir" "Example" }"#, other.appendingPathComponent("steamapps/appmanifest_123.acf"))
    write(#""installdir" "../Example""#, other.appendingPathComponent("steamapps/appmanifest_456.acf"))
    write("""
    <?xml version="1.0" encoding="UTF-8"?>
    <plist version="1.0"><dict>
    <key>CFBundleExecutable</key><string>Example</string>
    <key>CFBundleIdentifier</key><string>com.example.Game</string>
    <key>CFBundlePackageType</key><string>APPL</string>
    </dict></plist>
    """, game.appendingPathComponent("Contents/Info.plist"))
    let exe = game.appendingPathComponent("Contents/MacOS/Example")
    try! FileManager.default.createDirectory(at: exe.deletingLastPathComponent(), withIntermediateDirectories: true)
    try! FileManager.default.copyItem(at: URL(fileURLWithPath: "/usr/bin/true"), to: exe)
    write("newSpatialScalerWithDevice:", game.appendingPathComponent("Contents/Frameworks/Renderer.dylib"))
    write(#""installdir" "Windows Game""#, other.appendingPathComponent("steamapps/appmanifest_789.acf"))
    write("MTLFXTemporalScalerDescriptor", other.appendingPathComponent("steamapps/common/Windows Game/Game.exe"))
    check(!NativeGames.steamApps(steam).values.contains("789"), "skip Windows-only Steam games")
    let spatial = NativeGames.scan(roots: [apps], steamRoot: steam)
    check(spatial.count == 1 && spatial.first?.steamID == "123", "secondary Steam library, duplicate roots and traversal")
    check(spatial.first?.suggested == false, "spatial alone should not be suggested")
    write("newTemporalScalerWithDevice:compiler:", game.appendingPathComponent("Contents/Frameworks/Renderer.dylib"))
    let noSteam = scratch.appendingPathComponent("no-steam")
    let fromFolder = NativeGames.scan(roots: [], steamRoot: noSteam, folders: [apps.path, apps.deletingLastPathComponent().path])
    check(fromFolder.count == 1 && fromFolder.first?.suggested == true, "overlapping folders detect uncategorized MetalFX game once")
    check(NativeGames.scan(roots: [], steamRoot: noSteam).isEmpty, "forgetting folders stops discovery")
    let matches = NativeGames.scan(roots: [apps], steamRoot: steam, added: [game.path])
    check(matches.count == 1 && matches.first?.temporal == true, "detect renderer in embedded framework")
    let config = scratch.appendingPathComponent("client/config/config.vdf")
    check(NativeGames.notProtonGames(steam).isEmpty, "no compatibility config means no inherited runner")
    let runner = scratch.appendingPathComponent("client/compatibilitytools.d/notproton-fex-41428")
    try! FileManager.default.createDirectory(at: runner, withIntermediateDirectories: true)
    check(NativeGames.notProtonGames(steam).isEmpty, "a leftover runner folder is not an installed runner")
    write("tool", runner.appendingPathComponent("compatibilitytool.vdf"))
    check(NativeGames.notProtonGames(steam).map(\.id) == ["789"], "NotProton's own default needs no Steam mapping")
    check(NativeGames.scan(roots: [], steamRoot: steam).first?.steamID == "123", "NotProton's own default keeps native discovery")
    write(#""CompatToolMapping" { "789" { "name" "other" } }"#, config)
    check(NativeGames.notProtonGames(steam).isEmpty, "explicit other tool wins over NotProton's own default")
    write(#""CompatToolMapping" { "0" { "name" "other" } }"#, config)
    check(NativeGames.notProtonGames(steam).isEmpty, "other Steam default wins over NotProton's own default")
    try! FileManager.default.removeItem(at: runner)
    let globalRunner = #""Steam" { "CompatToolMapping" { "0" { "name" "NotProton_FEX" } } }"#
    write(globalRunner, config)
    write("helper", apps.appendingPathComponent("helper.exe"))
    check(NativeGames.notProtonGames(steam).map(\.id) == ["789"], "inherit global runner only for Windows games in shared library")
    check(NativeGames.compatibilityIDs(steam) == [], "global tool is not a game override")
    check(NativeGames.scan(roots: [], steamRoot: steam).first?.steamID == "123", "global runner keeps native discovery")
    check(NativeGames.notProtonGames(steam, scanForDLSS: false, onlyID: "789").count == 1, "validate inherited game at launch")
    check(NativeGames.notProtonGames(steam, scanForDLSS: false, onlyID: "123").isEmpty, "reject native game at launch")

    let local = steam.appendingPathComponent("common/Local Game")
    write(#""installdir" "Local Game""#, steam.appendingPathComponent("appmanifest_1178830.acf"))
    write("setup", local.appendingPathComponent("Setup.exe"))
    write("support", local.appendingPathComponent("_CommonRedist/Support.exe"))
    write("crash", local.appendingPathComponent("Engine/Binaries/Win64/CrashReportClient.exe"))
    check(NativeGames.notProtonGames(steam).map(\.id) == ["789"], "installers alone are not games")
    write("game", local.appendingPathComponent("Binaries/Win64/BrightMemory-Win64-Shipping.EXE"))
    check(Set(NativeGames.notProtonGames(steam).map(\.id)) == ["789", "1178830"], "scan primary and external libraries")
    write(#""CompatToolMapping" { "0" { "name" "notproton" } "789" { "name" "other" } "1178830" { "name" "" } }"#, config)
    check(NativeGames.notProtonGames(steam).map(\.id) == ["1178830"], "explicit other tool wins and cleared override inherits default")
    write(#""CompatToolMapping" { "0" { "name" "other" } "789" { "name" "notproton" } }"#, config)
    check(NativeGames.notProtonGames(steam).map(\.id) == ["789"], "explicit NotProton wins over other default")
    write(#""CompatToolMapping" { "0" { "name" "other" } }"#, config)
    check(NativeGames.notProtonGames(steam).isEmpty, "ignore other default")
    write(#""CompatToolMapping" { "0" { "name" "notproton" }"#, config)
    check(NativeGames.notProtonGames(steam).isEmpty, "ignore incomplete global configuration")

    write(#""Steam" { "CompatToolMapping" { "123" { "name" "notproton" "priority" "250" } } }"#, config)
    let mapped = NativeGames.notProtonGames(steam)
    check(mapped.count == 1 && mapped.first?.launchURL?.absoluteString == "steam://rungameid/123",
          "NotProton games use the Steam client")
    write(#""CompatToolMapping" { "789" { "name" "notproton_fex" } "123" { "name" "other" } }"#, config)
    check(NativeGames.notProtonGames(steam).map(\.id) == ["789"], "include Windows NotProton only")
    write(#""CompatToolMapping" { "789" { "name" "notproton-26.3" } "123" { "name" "notprotonother" } }"#, config)
    let plugins = other.appendingPathComponent("steamapps/common/Windows Game/Plugins/NVIDIA/Win64")
    write("FG", plugins.appendingPathComponent("nvngx_dlssg.dll"))
    write("RR", plugins.appendingPathComponent("nvngx_dlssd.dll"))
    check(NativeGames.notProtonGames(steam).first?.dlssDetected == false, "frame generation and RR alone do not confirm DLSS SR")
    write("SR", plugins.appendingPathComponent("NVNGX_DLSS.DLL"))
    let versioned = NativeGames.notProtonGames(steam)
    check(versioned.first?.dlssDetected == true, "detect nested DLSS Super Resolution DLL case insensitively")
    check(NativeGames.notProtonGames(steam, scanForDLSS: false).first?.dlssDetected == false, "launch validation skips DLL scan")
    check(versioned.count == 1 && versioned.first?.launchURL?.absoluteString == "steam://rungameid/789",
          "recognize versioned NotProton without matching unrelated tools")
    func vdfString(_ key: String, _ value: String) -> Data {
        Data([0x01]) + Data(key.utf8) + Data([0]) + Data(value.utf8) + Data([0])
    }
    func vdfInt32(_ key: String, _ value: Int32) -> Data {
        var le = value.littleEndian
        return Data([0x02]) + Data(key.utf8) + Data([0]) + withUnsafeBytes(of: &le) { Data($0) }
    }
    func vdfMap(_ key: String, _ body: Data) -> Data {
        Data([0x00]) + Data(key.utf8) + Data([0]) + body + Data([0x08])
    }
    let shortcutGame = scratch.appendingPathComponent("Shortcuts/Black Myth - Wukong")
    let shortcutExe = shortcutGame.appendingPathComponent("b1.exe")
    let shortcutNamed = scratch.appendingPathComponent("Shortcuts/Named/Custom Game.exe")
    write("pe", shortcutExe)
    write("pe", shortcutNamed)
    write("SR", shortcutGame.appendingPathComponent("Engine/Plugins/DLSS/nvngx_dlss.dll"))
    let shortcutsFile = scratch.appendingPathComponent("client/userdata/635386469/config/shortcuts.vdf")
    try FileManager.default.createDirectory(at: shortcutsFile.deletingLastPathComponent(), withIntermediateDirectories: true)
    let entry0 = vdfInt32("appid", -761378354) +
        vdfString("AppName", "") +
        vdfString("Exe", "\"\(shortcutExe.path)\"") +
        vdfString("StartDir", shortcutGame.path) +
        vdfString("LaunchOptions", "%command% -dx12") +
        vdfMap("tags", vdfString("0", "favorite"))
    let entry1 = vdfInt32("appid", 100) +
        vdfString("AppName", "Unmapped Game") +
        vdfString("Exe", "\"\(shortcutExe.path)\"") +
        vdfString("StartDir", shortcutGame.path)
    let entry2 = vdfInt32("appid", -1000) +
        vdfString("AppName", "Custom Game") +
        vdfString("Exe", "\"\(shortcutNamed.path)\" -dx12") +
        vdfString("StartDir", shortcutGame.path)
    let entryMissing = vdfInt32("appid", -2000) +
        vdfString("AppName", "Missing Exe") +
        vdfString("Exe", "\"\(shortcutGame.appendingPathComponent("missing.exe").path)\"") +
        vdfString("StartDir", shortcutGame.path)
    let shortcutBlob = vdfMap("shortcuts",
                              vdfMap("0", entry0) + vdfMap("1", entry1) + vdfMap("2", entry2) + vdfMap("3", entryMissing))
    try shortcutBlob.write(to: shortcutsFile)
    let shortcutID = String(UInt32(bitPattern: -761378354))
    let namedID = String(UInt32(bitPattern: -1000))
    write(#""CompatToolMapping" { "\#(shortcutID)" { "name" "notproton-26.3" } "\#(namedID)" { "name" "notproton-26.3" } "100" { "name" "other" } }"#, config)
    let secondAccount = scratch.appendingPathComponent("client/userdata/123/config/shortcuts.vdf")
    try FileManager.default.createDirectory(at: secondAccount.deletingLastPathComponent(), withIntermediateDirectories: true)
    try shortcutBlob.write(to: secondAccount)
    let foundShortcuts = NativeGames.notProtonGames(steam)
    check(foundShortcuts.map(\.id) == [shortcutID, namedID], "discover non-Steam shortcuts mapped to NotProton: \(foundShortcuts)")
    check(foundShortcuts.first?.name == "b1" && foundShortcuts.first?.isShortcut == true &&
          foundShortcuts.first?.dlssDetected == true &&
          foundShortcuts.first?.launchURL?.absoluteString == "steam://rungameid/\((UInt64(UInt32(bitPattern: -761378354)) << 32) | 0x0200_0000)",
          "shortcut metadata, DLSS scan, and 64-bit launch URL")
    check(foundShortcuts.last?.name == "Custom Game" &&
          foundShortcuts.last?.installation.path == shortcutNamed.deletingLastPathComponent().standardizedFileURL.path &&
          foundShortcuts.last?.dlssDetected == false,
          "unquote executable args and ignore an unrelated working directory")
    check(NativeGames.notProtonGames(steam, scanForDLSS: false).first?.dlssDetected == false,
          "shortcut launch check skips DLSS scan")
    try FileManager.default.removeItem(at: secondAccount)
    try Data([0x00, 0x73, 0x68]).write(to: shortcutsFile)
    check(NativeGames.notProtonGames(steam).isEmpty, "ignore incomplete shortcut records")
    write(#""CompatToolMapping" { "789" { "name" "notproton-26.3" } }"#, config)
    check(NativeGames.notProtonGames(steam).map(\.id) == ["789"], "ignore truncated shortcuts.vdf safely")
    try FileManager.default.removeItem(at: shortcutsFile)

    write(#""CompatToolMapping" { "0" { "name" "notproton" } "123" { "name" "other" } "789" { "name" "other" } "1178830" { "name" "other" } }"#, config)
    try shortcutBlob.write(to: shortcutsFile)
    check(NativeGames.notProtonGames(steam).isEmpty, "a default tool alone does not list hand-added programs")
    write(#""CompatToolMapping" { "\#(namedID)" { "name" "notproton" } }"#, config)
    check(NativeGames.notProtonGames(steam, scanForDLSS: false, onlyID: namedID).count == 1 &&
          NativeGames.notProtonGames(steam, scanForDLSS: false, onlyID: "789").isEmpty, "validate one shortcut at launch")
    try FileManager.default.removeItem(at: shortcutsFile)
    write(#""CompatToolMapping" { "123" { "name" "notproton" } }"#, config)
    check(NativeGames.compatibilityIDs(steam) == ["123"], "detect per-game tool override after scan")
    check(NativeGames.scan(roots: [apps], steamRoot: steam, added: [game.path], folders: [apps.path]).isEmpty,
          "hide mapped Steam games even if a native app remains or was manually added")
    write(#""Steam" { "CompatToolMapping" { "123" { "name" "" } "456" { "name" "other" } } "123" { "name" "Example" } }"#, config)
    check(NativeGames.scan(roots: [], steamRoot: steam).count == 1, "cleared override restores native actions")
    write(#""Steam" { "CompatToolMapping" {"#, config)
    check(NativeGames.scan(roots: [], steamRoot: steam).isEmpty, "skip Steam games during incomplete config writes")
    let launch = NativeLaunch(contents: scratch.appendingPathComponent("FSR 4.app/Contents"), mode: .lite)
    let binary = launch.contents.appendingPathComponent("Frameworks/libMFXSwitch.dylib")
    write("hook", binary)
    try FileManager.default.createDirectory(at: launch.root, withIntermediateDirectories: true)
    try FileManager.default.createSymbolicLink(atPath: launch.hook.path, withDestinationPath: "../../Frameworks/libMFXSwitch.dylib")
    let resolved = binary.resolvingSymlinksInPath().path
    let direct = launch.environment(["SteamAppId": "42"], steamID: spatial.first?.steamID)
    check(direct["SteamAppId"] == "123" && direct["SteamGameId"] == "123" &&
          direct["DYLD_INSERT_LIBRARIES"] == resolved, "direct native Steam launch")
    let settings = launch.environment(["DYLD_INSERT_LIBRARIES": launch.hook.path + ":overlay.dylib", "SteamAppId": "123", "FSR4_BUILD_DIR": "old"])
    check(settings["FSR4_BUILD_DIR"] == nil && settings["FSR4_PROFILE"] == "int8-lite", "isolate native profile")
    check(settings["SteamAppId"] == "123" && settings["DYLD_INSERT_LIBRARIES"] == resolved + ":overlay.dylib",
          "preserve Steam ID and overlay")
    try FileManager.default.removeItem(at: launch.hook)
    try FileManager.default.createSymbolicLink(at: launch.hook, withDestinationURL: config)
    check(launch.environment([:])["DYLD_INSERT_LIBRARIES"] == nil, "skip hook outside the bundle")
    check(launch.steamOptions == "\"" + launch.helper.path + "\" global %command%", "quoted Steam launch option")
}

// MARK: NotProton plugin lifecycle
do {
    let home = scratch.appendingPathComponent("Fake Home")
    let contents = scratch.appendingPathComponent("Plugin Test.app/Contents")
    let full = NotProtonPlugin(home: home, launch: NativeLaunch(contents: contents, mode: .full))
    let lite = NotProtonPlugin(home: home, launch: NativeLaunch(contents: contents, mode: .lite))
    check(!NotProtonPlugin.supportsPlugins("1.0.0") && NotProtonPlugin.supportsPlugins("1.3.0"), "plugin version gate")
    check(full.state.needsInstallation && NotProtonPlugin.State.repair.needsInstallation,
          "offer standalone installation and repair without game discovery")
    check(!NotProtonPlugin.State.conflict.needsInstallation && !NotProtonPlugin.State.installed.needsInstallation,
          "do not offer installation for unmanaged or installed plugins")
    check((try? full.install()) == nil && full.state == .absent, "reject missing runtime")
    let frameworkHook = contents.appendingPathComponent("Frameworks/libMFXSwitch.dylib")
    write("library", frameworkHook)
    try FileManager.default.createDirectory(at: full.launch.root, withIntermediateDirectories: true)
    try FileManager.default.createSymbolicLink(at: full.launch.hook, withDestinationURL: frameworkHook)
    write("shader", full.launch.root.appendingPathComponent("build/runtime-msl-v1/a"))
    write("device", full.launch.root.appendingPathComponent("iOS/Resources/Graphs/example"))
    try full.install()
    check(!exists(full.root.appendingPathComponent("iOS")), "Mac plugin excludes iOS SDK")
    let config = try String(contentsOf: full.config, encoding: .utf8)
    check(full.state == .installed && config.contains("inject = 1") &&
          config.contains("FSR4_REPLACE=1") && config.contains("FSR4_GLOBAL_MODE=1") && !config.contains("FSR4_PROFILE=") &&
          !config.contains("DYLD_") && !config.contains(contents.path), "standalone plugin")
    check(config.contains("group = FSR4Mac\n") && config.contains("label = FSR 4\n"), "branded Steam section")
    write(config.replacingOccurrences(of: "the mode selected in FSR4Mac", with: "the selected launcher mode"), full.config)
    check(full.state == .repair, "recognize earlier Steam description")
    write(config.replacingOccurrences(of: "group = FSR4Mac\n", with: ""), full.config)
    check(full.state == .repair, "recognize the previous ungrouped plugin")
    try full.install()
    check(full.state == .installed, "update the ungrouped plugin")
    check(full.configuration == lite.configuration, "plugin reads the global preference at launch")
    write("ANR helper", full.launch.root.appendingPathComponent("build/anr_helpers.metal"))
    check(full.state == .repair, "older NotProton plugin needs the frame generation update")
    try lite.install()
    check(full.state == .installed, "plugin update")
    write("new hook", frameworkHook)
    check(full.state == .repair, "detect newer plugin even with unchanged configuration")
    try full.install()
    check(full.state == .installed, "clear update after installing current hook")
    try FileManager.default.removeItem(at: full.root.appendingPathComponent("libfsr4hook.dylib"))
    check(full.state == .repair, "missing hook")
    try full.install()
    let sibling = full.config.deletingLastPathComponent().appendingPathComponent("other.conf")
    write("other", sibling)
    write("modified", full.config)
    check(full.state == .conflict && (try? full.remove()) == nil && (try? full.install()) == nil,
          "preserve modified config")
    try full.configuration.write(to: full.config)
    try full.remove()
    check(full.state == .absent && FileManager.default.fileExists(atPath: sibling.path), "remove only managed files")
    write("private", full.root.appendingPathComponent("mine"))
    check(full.state == .conflict && (try? full.install()) == nil, "protect unrelated runtime")
} catch {
    check(false, "NotProton plugin lifecycle: \(error)")
}

// MARK: Unified library actions
do {
    let mac = NativeGame(app: scratch.appendingPathComponent("Example.app"), executable: scratch,
                         steamID: "123", signing: .ordinary, temporal: true, suggested: true)
    let bottle = Bottle(name: "Example", conf: scratch.appendingPathComponent("Example/cxbottle.conf"),
                        installed: false, root: nil, profile: nil, panel: false)
    let windows = NotProtonGame(id: "123", name: "Example", installation: scratch)
    let initial = LibraryItem.sorted(games: [mac], steam: [windows], bottles: [bottle])
    check(initial.count == 3 && Set(initial.map(\.id)).count == 3, "same-name rows keep distinct actions")
    let refreshed = LibraryItem.sorted(games: [mac], steam: [windows, NotProtonGame(id: "1", name: "Alpha", installation: scratch)], bottles: [bottle])
    check(refreshed.first?.name == "Alpha", "sort across providers")
    func action(_ item: LibraryItem, ready: Bool = true, supported: Bool = true,
                plugin: NotProtonPlugin.State = .installed, confirmed: Bool = true) -> LibraryItem.Action {
        item.action(runtimeReady: ready, supportsPlugins: supported, plugin: plugin, steamConfirmed: confirmed)
    }
    check(action(.mac(mac), confirmed: false) == .setup, "unverified Steam game needs setup")
    check(action(.notProton(windows), confirmed: false) == .setup, "plugin alone cannot confirm game setup")
    let standalone = NativeGame(app: mac.app, executable: scratch, steamID: nil,
                                signing: .ordinary, temporal: true, suggested: true)
    check(action(.mac(standalone), confirmed: false) == .launch, "standalone Mac games launch directly")
    check(action(.mac(mac)) == .launch && action(.mac(mac), ready: false) == .setup, "Mac runtime readiness")
    let blocked = NativeGame(app: mac.app, executable: scratch, steamID: nil,
                             signing: .blocked(hardened: true, missing: []), temporal: true, suggested: false)
    check(action(.mac(blocked)) == .setup, "unsupported game needs setup")
    check(LibraryItem.mac(mac).section == .steam && LibraryItem.notProton(windows).section == .steam,
          "Steam tab holds Mac and NotProton games")
    check(LibraryItem.mac(standalone).section == .mac && LibraryItem.bottle(bottle).section == .crossover,
          "standalone games and bottles have their own tabs")
    check(LauncherSection.initial(saved: "", items: [.bottle(bottle)]) == .crossover, "first run opens the tab with content")
    check(LauncherSection.initial(saved: "", items: [.bottle(bottle), .mac(mac)]) == .steam, "Steam comes first when both have content")
    check(LauncherSection.initial(saved: "mac", items: [.bottle(bottle)]) == .mac, "remember the chosen tab")
    check(LauncherSection.initial(saved: "removed", items: []) == .steam, "ignore an unknown saved tab")
    check(action(.bottle(bottle)) == .install, "new bottle needs install")
    check(action(.notProton(windows)) == .launch, "ready plugin launches")
    check(action(.notProton(windows), supported: false) == .setup, "old NotProton needs setup")
    for state in [NotProtonPlugin.State.absent, .repair, .conflict] {
        check(action(.notProton(windows), plugin: state) == .setup, "plugin needs attention")
    }
}

// Wine injects the same plugin into the game and its helper processes.
do {
    func process(_ name: String, _ pid: pid_t, age: UInt64? = nil, app: UInt32 = 1903340) -> HookActivity {
        HookActivity(id: pid, name: name, secondsSinceFrame: age, metrics: nil,
                     fallback: false, steamID: app, steamRoute: .notProton)
    }
    for name in ["GameOverlayUI.exe", "gameoverlayui64.exe"] {
        func overlay(age: UInt64?) -> HookActivity {
            HookActivity(id: 15, name: name, secondsSinceFrame: age, metrics: nil,
                         fallback: false, steamID: 0, steamRoute: nil)
        }
        let active = overlay(age: 0)
        check(HookActivity.gameHosts([overlay(age: nil)]) { _ in true }.isEmpty, "hide idle CrossOver overlay")
        check(HookActivity.gameHosts([active]) { _ in false } == [active], "show rendering CrossOver overlay")
    }
    let helpers = ["Steam.exe", "services.exe", "winedevice.exe", "explorer.exe", "plugplay.exe",
                   "svchost.exe", "winedevice.exe", "rpcss.exe", "Expedition33_Steam.exe"]
        .enumerated().map { process($0.element, pid_t($0.offset + 1)) }
    let game = process("SandFall-Win64-Shipping.exe", 10)
    let other = process("other.exe", 11, app: 123)
    let folder = scratch.appendingPathComponent("Steam/steamapps/common/Game")
    let drive = scratch.appendingPathComponent("Steam/steamapps/compatdata/1903340/pfx/dosdevices/s:")
    try FileManager.default.createDirectory(at: drive.deletingLastPathComponent(), withIntermediateDirectories: true)
    try FileManager.default.createSymbolicLink(at: drive, withDestinationURL: scratch.appendingPathComponent("Steam"))
    write("exe", folder.appendingPathComponent("Win64/Game.exe"))
    let outside = folder.deletingLastPathComponent().appendingPathComponent("Game Demo/Other-Shipping.exe")
    write("exe", outside)
    try FileManager.default.createSymbolicLink(at: folder.appendingPathComponent("escape.exe"), withDestinationURL: outside)
    check(GameActivityScanner.contains(#"S:\steamapps\common\Game\Win64\Game.exe"#, in: folder, appID: 1903340),
          "resolve DOS drive and accept arbitrary game executable names")
    for path in [outside.path, folder.appendingPathComponent("escape.exe").path, "C:/windows/system32/other.exe"] {
        check(!GameActivityScanner.contains(path, in: folder, appID: 1903340), "reject unrelated paths and symlink escapes")
    }
    let customFolder = scratch.appendingPathComponent("Downloads/External Game")
    write("exe", customFolder.appendingPathComponent("Bin/Game.exe"))
    let zDrive = scratch.appendingPathComponent("Steam/steamapps/compatdata/3533588942/pfx/dosdevices/z:")
    try FileManager.default.createDirectory(at: zDrive.deletingLastPathComponent(), withIntermediateDirectories: true)
    try FileManager.default.createSymbolicLink(at: zDrive, withDestinationURL: scratch)
    check(GameActivityScanner.contains(#"Z:\Downloads\External Game\Bin\Game.exe"#, in: customFolder,
                                     appID: 3533588942, steamRoot: scratch.appendingPathComponent("Steam/steamapps")),
          "resolve Wine drive letters for non-Steam shortcuts outside steamapps")
    let impostor = process("Other-Shipping.exe", 13)
    let crashpad = process("crashpad_handler.exe", 14)
    func filtered(_ records: [HookActivity]) -> [HookActivity] {
        HookActivity.gameHosts(records) { $0.id != impostor.id }
    }
    check(filtered(helpers + [impostor, crashpad]).isEmpty, "idle helpers cannot confirm Steam setup")
    check(filtered(helpers + [game, other, impostor, crashpad]) == [game, other], "prefer actual game paths")
    check(game.displayName(titles: ["1903340": "Clair Obscur: Expedition 33"]) == "Clair Obscur: Expedition 33" &&
          game.displayName(titles: [:]) == game.name, "Steam title with executable fallback")
    for age in [UInt64(0), 80] {
        let renderers = [process("steam.exe", 1, age: age), process("Expedition33_Steam.exe", 9, age: age)]
        check(filtered(renderers + [game, other]) == renderers + [other], "keep helpers that have rendered")
    }
} catch { check(false, "Steam folder matching: \(error)") }

// MARK: Live hook state
do {
    let dir = scratch.appendingPathComponent("activity")
    try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
    let file = dir.appendingPathComponent("\(getpid())-\(UUID().uuidString).live")
    let fd = open(file.path, O_RDWR | O_CREAT | O_EXLOCK | O_EXCL, 0o600)
    precondition(fd >= 0)
    func record(_ timestamp: UInt64) {
        var time = timestamp
        precondition(pwrite(fd, &time, 8, 0) == 8)
    }
    func state(_ now: UInt64) -> Bool? { HookActivity.snapshot(in: dir, now: now).first?.active }
    func host(_ now: UInt64) -> HookActivity { HookActivity.snapshot(in: dir, now: now)[0] }
    record(0)
    let idle = host(1)
    check(idle.secondsSinceFrame == nil && idle.indicator == .loaded, "never active is yellow")
    check(state(1) == false, "hook loaded before any frames")
    record(1)
    check(state(1_000_000_000) == true, "recent FSR frame")
    check(state(1_000_000_001) == false, "active label expires after one second")
    let paused = host(1_000_000_001)
    check(paused.secondsSinceFrame == 1 && paused.recent && paused.message != idle.message, "paused shows last activity")
    let active = host(1_000_000_000)
    check(active.indicator == .active && paused.indicator == .recent, "solid green becomes a ring at one second")
    check(host(10_000_000_000).indicator == .recent && host(10_000_000_001).indicator == .loaded, "ring turns yellow at ten seconds")
    check(!host(60_000_000_001).recent && host(60_000_000_001).secondsSinceFrame == 60, "yellow after a minute with history")
    check(host(1).metrics == nil, "timestamp-only hooks still work")
    let dimensions = UInt64(1280) | (UInt64(720) << 16) | (UInt64(1920) << 32) | (UInt64(1080) << 48)
    func metrics(_ fps: UInt64) {
        var values = (dimensions, fps)
        precondition(pwrite(fd, &values, 16, 8) == 16)
    }
    metrics(0)
    check(host(1).metrics == "1280×720 → 1920×1080", "show resolution while sampling FPS")
    metrics(61)
    check(host(60_000_000_000).metrics == "1280×720 → 1920×1080 · 61 FPS", "hold final FPS for one minute")
    check(host(60_000_000_001).metrics == nil, "drop metrics after one minute")
    var fallback: UInt64 = 1
    precondition(pwrite(fd, &fallback, 8, 24) == 8)
    check(host(1).fallback && host(1).message.contains("61 FPS"), "fallback with metrics")
    var gpu: UInt64 = 2_567_000
    precondition(pwrite(fd, &gpu, 8, 32) == 8)
    check(host(1).metrics?.contains("2.57") == true && host(1).metrics?.contains("61 FPS") == true, "GPU cost beside FPS")
    check(host(30_000_000_000).metrics == host(1).metrics && host(30_000_000_000).indicator == .loaded, "keep readings after the ring expires")
    let suite = "FSR4Mac-test-" + UUID().uuidString
    let defaults = UserDefaults(suiteName: suite)!
    defer { defaults.removePersistentDomain(forName: suite) }
    check(host(1).steamRoute == nil, "legacy hooks cannot confirm game setup")
    record(0)
    var identity = (UInt32(123), UInt32(2))
    precondition(pwrite(fd, &identity, 8, 40) == 8)
    host(1).rememberSteamSetup(options: "path", defaults: defaults)
    check(SteamSetupRoute.notProton.confirmed("123", options: "path", defaults: defaults) &&
          !SteamSetupRoute.notProton.confirmed("456", options: "path", defaults: defaults) &&
          !SteamSetupRoute.native.confirmed("123", options: "path", defaults: defaults),
          "loaded plugin verifies only the matching Steam game and route without frames")
    identity.1 = 1
    precondition(pwrite(fd, &identity, 8, 40) == 8)
    host(1).rememberSteamSetup(options: "path", defaults: defaults)
    check(SteamSetupRoute.native.confirmed("123", options: "path", defaults: defaults) &&
          !SteamSetupRoute.native.confirmed("123", options: "moved", defaults: defaults),
          "moving the native helper requires new launch options")
    identity.0 = 0
    precondition(pwrite(fd, &identity, 8, 40) == 8)
    host(1).rememberSteamSetup(options: "path", defaults: defaults)
    let executable = Bundle.main.executableURL!.resolvingSymlinksInPath().path
    check(SteamSetupRoute.native.confirmed(executable, options: "path", defaults: defaults), "native path fallback")
    record(12_000_000_000)
    check(state(12_000_000_001) == true, "rendering resumed")
    check(host(12_000_000_001).frameGeneration == nil, "older hooks do not imply frame generation")
    var fg = (UInt64(20_000_000_000), UInt64(2_500_000), UInt64(2))
    precondition(pwrite(fd, &fg, 24, 48) == 24)
    let generating = host(20_000_000_001)
    check(generating.active && generating.frameGeneration?.message.contains("ANR 2× · 2.50 ms") == true &&
          !generating.message.contains("Upscaling active"), "FG activity independent of upscaling")
    check(host(21_000_000_000).indicator == .recent && host(21_000_000_000).frameGeneration?.age == 1,
          "FG pauses after one second")
    check(host(80_000_000_000).frameGeneration == nil, "expire FG readings after a minute")
    fg.2 = 4
    precondition(pwrite(fd, &fg, 24, 48) == 24)
    check(host(20_000_000_001).frameGeneration?.message.contains("MetalFX fallback") == true, "show real fallback")
    fg.2 = 0
    precondition(pwrite(fd, &fg, 24, 48) == 24)
    check(host(20_000_000_001).frameGeneration == nil, "priming is not generation")
    close(fd)
    check(state(12_000_000_002) == nil && !exists(file), "stale hook record removed")
} catch { check(false, "hook activity: \(error)") }

// MARK: Shared MFXSwitch directory
do {
    let support = scratch.appendingPathComponent("Overrides Test/Application Support")
    let runtime = scratch.appendingPathComponent("Installed App/NativeRuntime")
    let emptySystem = scratch.appendingPathComponent("Empty System")
    let missing = MFXSwitch(support: support, runtime: runtime, machineSupport: emptySystem)
    let fm = FileManager.default
    check(missing.directory.path == support.appendingPathComponent("MFXSwitch").path, "MFXSwitch registry path")
    check((try? missing.register()) == nil, "reject missing provider")
    write("library", runtime.appendingPathComponent("lib/libMFXSwitch.dylib"))
    for badID in ["../escape", "a/b.c", "bad..id", "", String(repeating: "a", count: 256) + ".id"] {
        write(#"{"schemaVersion":1,"id":"\#(badID)","name":"FSR","overrides":["temporal-upscaling"]}"#,
              runtime.appendingPathComponent("manifest.json"))
        let invalid = MFXSwitch(support: support, runtime: runtime, machineSupport: emptySystem)
        try invalid.registerAtLaunch()
        check(invalid.registration == .blocked && !exists(invalid.directory), "reject unsafe provider ID")
    }
    write(#"{"schemaVersion":1,"id":"io.github.example.fork","name":"FSR","overrides":["temporal-upscaling"]}"#,
          runtime.appendingPathComponent("manifest.json"))
    let fsr = MFXSwitch(support: support, runtime: runtime, machineSupport: emptySystem)
    check(fsr.provider.lastPathComponent == "io.github.example.fork", "register the bundled fork ID")
    write("", runtime.appendingPathComponent("build/runtime-msl-v1"))
    let system = scratch.appendingPathComponent("System Support")
    let shared = system.appendingPathComponent("MFXSwitch")
    let scoped = MFXSwitch(support: support, runtime: runtime, machineSupport: system)
    let systemProvider = shared.appendingPathComponent("providers/" + fsr.provider.lastPathComponent)
    try fm.createDirectory(at: systemProvider.deletingLastPathComponent(), withIntermediateDirectories: true)
    try fm.createSymbolicLink(at: systemProvider, withDestinationURL: runtime)
    let systemLink = shared.appendingPathComponent("default")
    try fm.createSymbolicLink(atPath: systemLink.path, withDestinationPath: "providers/" + fsr.provider.lastPathComponent)
    check(scoped.registeredProvider(fsr.provider.lastPathComponent)?.path == systemProvider.path, "machine provider discovery")
    try scoped.registerAtLaunch()
    check(scoped.current == .other(systemProvider.path) && !exists(scoped.selection), "inherit machine default")
    check(scoped.registeredProvider(fsr.provider.lastPathComponent)?.path == fsr.provider.path, "user ID wins")
    check((try? scoped.makeDefault()) == nil, "respect machine default until approved")
    try scoped.makeDefault(replacing: systemProvider.path)
    check(scoped.current == .ours && exists(systemLink), "override in user scope")
    try scoped.unregister()
    check(scoped.current == .other(systemProvider.path) && exists(systemProvider), "return to machine default")
    let bundled = scratch.appendingPathComponent("Host.app/Contents/Resources/MFXSwitch")
    let binary = scratch.appendingPathComponent("Host.app/Contents/Frameworks/libMFXSwitch.dylib")
    write("library", binary)
    let bridge = bundled.appendingPathComponent("lib/libMFXSwitch.dylib")
    try fm.createDirectory(at: bridge.deletingLastPathComponent(), withIntermediateDirectories: true)
    try fm.createSymbolicLink(at: bridge, withDestinationURL: binary)
    check(MFXSwitch.library(in: bundled) != nil, "same bundle library")
    try fm.removeItem(at: bridge)
    try fm.createSymbolicLink(at: bridge, withDestinationURL: runtime.appendingPathComponent("lib/libMFXSwitch.dylib"))
    check(MFXSwitch.library(in: bundled) == nil, "reject link outside app")
    try fsr.registerAtLaunch()
    try fsr.registerAtLaunch()
    check(fsr.registration == .ours && fsr.current == .ours, "launch claims empty default once")
    let updatePath = scratch.appendingPathComponent("Update/NativeRuntime")
    try fm.createDirectory(at: updatePath.deletingLastPathComponent(), withIntermediateDirectories: true)
    try fm.copyItem(at: runtime, to: updatePath)
    let updated = MFXSwitch(support: support, runtime: updatePath, machineSupport: emptySystem)
    try updated.registerAtLaunch()
    check(updated.registration == .ours && updated.current == .ours &&
          updated.selection.resolvingSymlinksInPath() == updated.runtime.resolvingSymlinksInPath(),
          "launch replaces a previous copy under the same ID")
    try fsr.register()
    check(fsr.registration == .ours && fsr.current == .ours, "explicit registration replaces by ID")
    let dev = scratch.appendingPathComponent("Local/NativeRuntime")
    try fm.createDirectory(at: dev.deletingLastPathComponent(), withIntermediateDirectories: true)
    try fm.copyItem(at: runtime, to: dev)
    write(#"{"schemaVersion":1,"id":"io.github.example.fork.local","name":"FSR","overrides":["temporal-upscaling"]}"#,
          dev.appendingPathComponent("manifest.json"))
    let local = MFXSwitch(support: support, runtime: dev, machineSupport: emptySystem)
    try local.registerAtLaunch()
    check(local.provider.path == fsr.provider.path + ".local" && local.registration == .ours &&
          fsr.registration == .ours && fsr.current == .ours, "local preserves the release default")
    try local.makeDefault(replacing: "providers/" + fsr.provider.lastPathComponent)
    try updated.registerAtLaunch()
    check(local.current == .ours && updated.registration == .ours, "release update preserves local default")
    try updated.unregister()
    try local.unregister()
    try fm.createSymbolicLink(at: fsr.provider, withDestinationURL: scratch.appendingPathComponent("Deleted App"))
    try updated.registerAtLaunch()
    check(updated.registration == .ours && updated.current == .ours, "repair stale provider by ID")
    try updated.unregister()
    try fsr.register()
    try fsr.register()
    check(fsr.registration == .ours && fsr.current == .missing, "register without claiming default")
    check(fsr.mode == .full, "initial provider mode")
    for mode in NativeMode.allCases {
        try fsr.setMode(mode)
        check(fsr.mode == mode, "persist mode " + mode.rawValue)
    }
    for mode in NativeMode.allCases {
        switch mode {
        case .system:
            check(mode.performance == nil && mode.quality == nil, "unknown system scaler has no ratings")
        case .v3, .v4:
            check(mode.performance == .high && mode.quality == .low, "MetalFX temporal ratings")
        case .bbr:
            check(mode.performance == .low && mode.quality == .medium, "BBR ratings")
        case .full:
            check(mode.performance == .low && mode.quality == .high, "Full ratings")
        case .lite, .fullRG, .liteRG:
            check(mode.performance == .medium && mode.quality == .medium, "Lite and RG ratings")
        }
    }
    try fsr.setMode(.lite)
    check(fsr.mode == .lite, "save provider mode")
    try fsr.makeDefault()
    check(fsr.current == .ours && fsr.selection.resolvingSymlinksInPath().path == runtime.resolvingSymlinksInPath().path,
          "resolve default through provider")
    try fsr.clearDefault()
    let other = fsr.directory.appendingPathComponent("providers/other/manifest.json")
    write("keep", other)
    try fm.createSymbolicLink(atPath: fsr.selection.path, withDestinationPath: "providers/other")
    check((try? fsr.makeDefault()) == nil && fsr.current == .other("providers/other"), "require approval")
    try fsr.unregister()
    check(fsr.current == .other("providers/other") && fsr.registration == .missing, "preserve another default")
    try fsr.registerAtLaunch()
    check(fsr.registration == .ours && fsr.current == .other("providers/other"), "startup preserves default")
    let anr = scratch.appendingPathComponent("Installed App/NativeRuntimeANR")
    let marker = fsr.anrDirectory.appendingPathComponent("current/manifest.json")
    write("{}", marker)
    try fm.copyItem(at: runtime, to: anr)
    check((try? fsr.register()) == nil && fsr.registration == .ours, "reject missing frame generation flag")
    write(#"{"schemaVersion":1,"id":"io.github.example.fork","name":"FSR","overrides":["temporal-upscaling","frame-generation"]}"#,
          anr.appendingPathComponent("manifest.json"))
    try fsr.register()
    check(fsr.provider.resolvingSymlinksInPath().path == anr.resolvingSymlinksInPath().path && fsr.current == .other("providers/other"), "setup preserves another default")
    try fm.removeItem(at: marker)
    try fsr.registerAtLaunch()
    check(fsr.provider.resolvingSymlinksInPath().path == runtime.resolvingSymlinksInPath().path && fsr.current == .other("providers/other"), "removed ANR restores temporal only")
    try fm.removeItem(at: fsr.selection)
    try fm.createSymbolicLink(atPath: fsr.selection.path, withDestinationPath: "providers/dangling")
    try fsr.registerAtLaunch()
    check((try? fsr.makeDefault(replacing: "providers/other")) == nil &&
          fsr.current == .other("providers/dangling"), "reject stale consent even for dangling link")
    try fsr.makeDefault(replacing: "providers/dangling")
    check(fsr.current == .ours, "approved replacement")
    try fsr.unregister()
    check(fsr.current == .missing && fsr.registration == .missing, "remove both FSR links")
    try fsr.register()
    let providers = fsr.provider.deletingLastPathComponent()
    let linked = scratch.appendingPathComponent("Model App")
    let older = providers.appendingPathComponent("org.example.older")
    write(#"{"schemaVersion":1,"id":"org.example.newer","kind":"model","name":"Model","overrides":["temporal-upscaling"]}"#,
          linked.appendingPathComponent("manifest.json"))
    write("library", linked.appendingPathComponent("lib/libMFXSwitch.dylib"))
    write(#"{"schemaVersion":1,"id":"org.example.older","name":"Older","overrides":["frame-generation"]}"#,
          older.appendingPathComponent("manifest.json"))
    write("library", older.appendingPathComponent("lib/libMFXSwitch.dylib"))
    usleep(20_000)
    let newer = providers.appendingPathComponent("org.example.newer")
    try fm.createSymbolicLink(at: newer, withDestinationURL: linked)
    try fm.createSymbolicLink(at: providers.appendingPathComponent("broken"), withDestinationURL: scratch.appendingPathComponent("missing"))
    try fm.createSymbolicLink(at: providers.appendingPathComponent("wrong-id"), withDestinationURL: linked)
    write("updated", older.appendingPathComponent("updated"))
    try fsr.makeDefault()
    try fsr.clearDefault()
    check(fsr.current == .other("providers/org.example.newer") && fsr.registration == .ours,
          "clear selects newest valid registration by symlink creation time")
    try fsr.makeDefault(replacing: "providers/org.example.newer")
    try fm.removeItem(at: newer)
    try fsr.unregister()
    check(fsr.current == .other("providers/org.example.older") && fsr.registration == .missing,
          "unregister active provider selects remaining legacy registration")
    try fsr.registerAtLaunch()
    check(fsr.registration == .ours && fsr.current == .other("providers/org.example.older"), "startup preserves default")
    try fm.removeItem(at: fsr.selection)
    write("user file", fsr.selection)
    try fsr.registerAtLaunch()
    check((try? fsr.makeDefault()) == nil && fsr.current == .blocked, "preserve occupied default path")
    try fsr.unregister()
    write("another registration", fsr.provider)
    try fsr.registerAtLaunch()
    check((try? fsr.register()) == nil && fsr.registration == .blocked, "reject provider collision")
    try fsr.unregister()
    check((try? String(contentsOf: other, encoding: .utf8)) == "keep" &&
          fm.fileExists(atPath: fsr.provider.path) && fm.fileExists(atPath: fsr.selection.path),
          "no changes to unrelated files")
} catch {
    check(false, "MFXSwitch lifecycle: \(error)")
}

// MARK: D3DMetal universal headers and backup identity
do {
    func thin(_ cpu: UInt32, uuid: UInt8) -> Data {
        var bytes = Data(count: 4096)
        func put(_ position: Int, _ value: UInt32) {
            withUnsafeBytes(of: value.littleEndian) { bytes.replaceSubrange(position..<position+4, with: $0) }
        }
        put(0, 0xfeedfacf)
        put(4, cpu)
        put(12, 6)
        put(16, 2)
        put(20, 176)
        put(32, 0x19)
        put(36, 152)
        put(96, 1)
        bytes.replaceSubrange(104..<111, with: "__text\0".utf8)
        put(152, 512)
        put(184, 0x1b)
        put(188, 24)
        bytes[192] = uuid
        return bytes
    }
    let intel = thin(0x01000007, uuid: 1)
    let arm = thin(0x0100000c, uuid: 2)
    for wide in [false, true] {
        var fat = Data()
        func appendWord(_ value: UInt32) {
            withUnsafeBytes(of: value.bigEndian) { fat.append(contentsOf: $0) }
        }
        appendWord(wide ? 0xcafebabf : 0xcafebabe)
        appendWord(2)
        for (cpu, offset) in [(0x01000007, 4096), (0x0100000c, 8192)] {
            appendWord(UInt32(cpu))
            appendWord(0)
            if wide { appendWord(0) }
            appendWord(UInt32(offset))
            if wide { appendWord(0) }
            appendWord(4096)
            appendWord(12)
            if wide { appendWord(0) }
        }
        fat.count = 4096
        fat.append(intel)
        fat.append(arm)
        let original = try D3DMetal(bytes: fat)
        let updated = try D3DMetal(bytes: original.addingHook())
        try updated.verifyBackup(original)
        check(updated.slices.count == 2 && updated.slices.allSatisfy { $0.patched && $0.commands == 3 },
              "both universal slices receive the hook")
        check(updated.bytes.prefix(4096) == fat.prefix(4096), "preserve fat header and padding")
        check((try? updated.addingHook()) == nil, "reject a second hook")
        fat[8192 + 192] = 3
        check((try? updated.verifyBackup(D3DMetal(bytes: fat))) == nil, "reject backup from another build")
        fat[8192 + 208] = 1
        check((try? D3DMetal(bytes: fat).addingHook()) == nil, "reject occupied padding in second slice")
        fat.removeLast()
        check((try? D3DMetal(bytes: fat)) == nil, "reject truncated slice")
    }
    for bytes in [intel, arm] {
        let original = try D3DMetal(bytes: bytes)
        let updated = try D3DMetal(bytes: original.addingHook())
        try updated.verifyBackup(original)
        check(updated.slices.count == 1 && updated.patched, "thin dylib remains thin")
    }
    check((try? D3DMetal(bytes: thin(7, uuid: 3))) == nil, "reject unsupported CPU")
    check((try? D3DMetal(bytes: Data())) == nil, "reject empty binary")
} catch {
    check(false, "D3DMetal layout: \(error)")
}

// MARK: updates

do {
    func version(_ text: String) -> AppVersion { AppVersion(text)! }
    check(version("5.10") > version("5.9") && version("5.3.1") > version("5.3") && version("6") > version("5.99"), "numeric version order")
    check(version("5.3") == version("5.3.0") && !(version("5.3") < version("5.3.0")), "missing parts are zero")
    check(AppVersion("dev") == nil && AppVersion("") == nil && AppVersion("5.") == nil && AppVersion("5.-1") == nil, "reject other version text")

    let root = scratch.appendingPathComponent("updates")
    let bundleID = "org.fsr4mac.update-test"
    /// A tiny signed app that stands in for FSR4Mac.
    func makeApp(_ folder: String, version: String, identifier: String = bundleID) -> URL {
        let app = root.appendingPathComponent(folder + "/Test App.app")
        let executable = app.appendingPathComponent("Contents/MacOS/Test")
        try! FileManager.default.createDirectory(at: executable.deletingLastPathComponent(), withIntermediateDirectories: true)
        try! FileManager.default.copyItem(atPath: "/usr/bin/true", toPath: executable.path)
        let info: NSDictionary = ["CFBundleIdentifier": identifier, "CFBundleShortVersionString": version,
                                  "CFBundleExecutable": "Test", "CFBundlePackageType": "APPL"]
        try! info.write(to: app.appendingPathComponent("Contents/Info.plist"))
        write("version " + version, app.appendingPathComponent("Contents/Resources/data.txt"))
        check(runCommand("/usr/bin/codesign", ["--force", "--deep", "--sign", "-", app.path]).ok, "sign the test app")
        return app
    }
    func zip(_ app: URL) -> URL {
        let archive = app.deletingLastPathComponent().appendingPathComponent("update.zip")
        check(runCommand("/usr/bin/ditto", ["-c", "-k", "--keepParent", app.path, archive.path]).ok, "zip the test app")
        return archive
    }
    func describe(_ archive: URL, version: String, sha256: String? = nil, system: String = "26.0", identifier: String = bundleID) -> AppRelease {
        let data = try! Data(contentsOf: archive)
        return AppRelease(bundleID: identifier, version: version, minimumSystem: system, archive: archive, size: data.count,
                          sha256: sha256 ?? SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined(),
                          notes: URL(string: "https://example.com")!)
    }
    func result(_ operation: @escaping @Sendable () async throws -> Void) -> UpdateError? {
        nonisolated(unsafe) var finished = false
        nonisolated(unsafe) var failure: UpdateError?
        Task.detached {
            do { try await operation() } catch { failure = error as? UpdateError ?? .failed(String(describing: error)) }
            finished = true
        }
        wait(60) { finished }
        check(finished, "update finished")
        return failure
    }
    func installedVersion(_ app: URL) -> String? {
        try? String(contentsOf: app.appendingPathComponent("Contents/Resources/data.txt"), encoding: .utf8)
    }

    let archive = zip(makeApp("new", version: "5.4"))
    let release = describe(archive, version: "5.4")

    // The feed
    let key = Curve25519.Signing.PrivateKey()
    func feed(_ release: AppRelease, signedBy signer: Curve25519.Signing.PrivateKey = key, tamper: Bool = false) -> Data {
        var payload = try! JSONEncoder().encode(release)
        let signature = try! signer.signature(for: payload)
        if tamper { payload = Data(String(decoding: payload, as: UTF8.self).replacingOccurrences(of: "5.4", with: "5.5").utf8) }
        return try! JSONEncoder().encode(["payload": payload, "signature": signature])
    }
    func source(_ current: String) -> UpdateSource {
        UpdateSource(feed: root.appendingPathComponent("feed.json"), key: key.publicKey.rawRepresentation, bundleID: bundleID, current: AppVersion(current)!)
    }
    func rejected(_ data: Data) -> Bool {
        do { _ = try source("5.3").newest(in: data); return false } catch { return error as? UpdateError == .untrusted }
    }
    check((try? source("5.3").newest(in: feed(release))) == .some(release), "accept a signed newer version")
    check((try? source("5.4").newest(in: feed(release))) == .some(nil), "the same version is not an update")
    check((try? source("5.10").newest(in: feed(release))) == .some(nil), "never downgrade")
    check((try? source("5.3").newest(in: feed(describe(archive, version: "5.4", system: "99.0")))) == .some(nil), "skip versions for a newer macOS")
    check(rejected(feed(release, signedBy: .init())), "reject another key")
    check(rejected(feed(release, tamper: true)), "reject a changed feed")
    check(rejected(feed(describe(archive, version: "5.4", identifier: "org.example.other"))), "reject another app")
    check(rejected(Data("{}".utf8)) && rejected(Data("<html>".utf8)), "reject other content")
    check(UpdateSource.bundled() == nil, "a build without a feed never checks")

    let feedURL = root.appendingPathComponent("feed.json")
    let live = source("5.3")
    check(result { _ = try await live.newest() } == .unavailable, "missing feed")
    try! feed(release).write(to: feedURL)
    check(result { if try await live.newest() != release { throw UpdateError.untrusted } } == nil, "load the feed")

    // Installation
    let app = makeApp("installed", version: "5.3")
    let installer = UpdateInstaller(app: app)
    for (bad, message) in [(describe(archive, version: "5.4", sha256: String(repeating: "0", count: 64)), "wrong checksum"),
                           (describe(archive, version: "5.5"), "version differs from the feed"),
                           (describe(archive, version: "5.4", identifier: "org.example.other"), "another bundle ID")] {
        check(result { try await installer.install(bad) { _ in } } == .damaged && installedVersion(app) == "version 5.3", message)
    }
    let broken = makeApp("broken", version: "5.4")
    write("changed after signing", broken.appendingPathComponent("Contents/Resources/data.txt"))
    let brokenRelease = describe(zip(broken), version: "5.4")
    check(result { try await installer.install(brokenRelease) { _ in } } == .damaged && installedVersion(app) == "version 5.3", "broken code signature")
    let missing = AppRelease(bundleID: bundleID, version: "5.4", minimumSystem: "26.0", archive: root.appendingPathComponent("missing.zip"),
                             size: 1, sha256: "", notes: release.notes)
    check(result { try await installer.install(missing) { _ in } } == .unavailable, "missing archive")
    let translocated = UpdateInstaller(app: URL(fileURLWithPath: "/private/var/folders/x/AppTranslocation/1/d/FSR4Mac.app"))
    check(result { try await translocated.install(release) { _ in } } == .notInstalled, "a quarantined copy cannot update itself")

    check(result { try await installer.install(release) { _ in } } == nil && installedVersion(app) == "version 5.4", "install the update")
    check(runCommand("/usr/bin/codesign", ["--verify", "--deep", "--strict", app.path]).ok, "installed update keeps its signature")
    let leftovers = try! FileManager.default.contentsOfDirectory(atPath: app.deletingLastPathComponent().path)
    check(leftovers == ["Test App.app"], "no files left behind: \(leftovers)")
    if geteuid() != 0 {
        let locked = app.deletingLastPathComponent()
        try! FileManager.default.setAttributes([.posixPermissions: 0o555], ofItemAtPath: locked.path)
        check(result { try await installer.install(release) { _ in } } == .denied, "a folder without write access")
        try! FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: locked.path)
    }
}

// MARK: outdated bottles

do {
    let root = scratch.appendingPathComponent("outdated")
    let resources = root.appendingPathComponent("Resources"), support = root.appendingPathComponent("Support")
    let framework = root.appendingPathComponent("CrossOver/D3DMetal")
    let panel = "FSR4 Panel.app/Contents/MacOS/FSR4 Panel"
    write("hook 2", resources.appendingPathComponent("NativeRuntime/libfsr4hook.dylib"))
    write("shader", resources.appendingPathComponent("NativeRuntime/build/a/x.metallib"))
    write("panel 2", resources.appendingPathComponent("CrossOver/" + panel))
    write("hook 2", root.appendingPathComponent("CrossOver/libfsr4hook.dylib"))
    write("shader", support.appendingPathComponent("BottleRuntime/build/a/x.metallib"))
    write("panel 2", support.appendingPathComponent("dist/crossover/" + panel))
    let previousRoot = ProcessInfo.processInfo.environment["FSR4_INSTALLER_ROOT"]
    setenv("FSR4_INSTALLER_ROOT", support.path, 1)
    defer { if let previousRoot { setenv("FSR4_INSTALLER_ROOT", previousRoot, 1) } else { unsetenv("FSR4_INSTALLER_ROOT") } }
    func outdated(installed: Bool = true) -> Bool {
        let bottle = Bottle(name: "Games", conf: root.appendingPathComponent("cxbottle.conf"), installed: installed, root: support.path,
                            profile: nil, panel: true, framework: framework.path)
        return BottleInstaller(tools: resources.appendingPathComponent("CrossOver"), intelAvailable: false) { _ in }.isOutdated(bottle)
    }
    check(!outdated(), "a current bottle")
    for (path, old, current) in [("CrossOver/libfsr4hook.dylib", "hook 1", "hook 2"),
                                 ("Support/dist/crossover/" + panel, "panel 1", "panel 2"),
                                 ("Support/BottleRuntime/build/a/x.metallib", "older shader", "shader")] {
        write(old, root.appendingPathComponent(path))
        check(outdated(), "outdated \(path)")
        check(!outdated(installed: false), "a bottle without FSR 4 needs no update")
        write(current, root.appendingPathComponent(path))
    }
    write("new", resources.appendingPathComponent("NativeRuntime/build/b.metallib"))
    check(outdated(), "a new shader file")
}

// MARK: End to end (opt-in, a few minutes)
//   FSR4_E2E="build/.../FSR4Mac.app/Contents/Resources/CrossOver" \
//   FSR4_INSTALLER_CROSSOVER="/path/to/a/CrossOver copy.app" build/tests/installer_test
// Runs InstallerModel.install() and restore() on a fake bottle. Set
// FSR4_INSTALLER_ROOT and FSR4_INSTALLER_BOTTLES to temporary folders.
// FSR4_INSTALLER_CROSSOVER is required: on CrossOver 26 the install patches
// D3DMetal inside the selected app, so the test must use a copy, never the
// app in /Applications.

if let tool = ProcessInfo.processInfo.environment["FSR4_E2E"] {
    if SystemCheck.crossoverOverride == nil {
        print("  end to end: skipped (set FSR4_INSTALLER_CROSSOVER to a CrossOver copy)")
    } else {
        let bottles = Bottles.directory
        let conf = bottles.appendingPathComponent("E2E Bottle/cxbottle.conf")
        write("[EnvironmentVariables]\n\"WINEDEBUG\" = \"-all\"\n", conf)
        let model = InstallerModel(payload: BundledPayload(version: "e2e", tools: URL(fileURLWithPath: tool)))
        model.refresh()
        wait(60) { !model.checking }
        model.selectedID = model.bottles.first { $0.name == "E2E Bottle" }?.id
        check(model.canInstall, "can install: requirements \(model.requirementsMet)")
        check(!model.panel, "panel defaults off")
        model.panel = true
        model.syncOptions()
        check(!model.panel, "new bottle does not inherit another bottle's panel")
        model.install()
        var steps = Set<String>()
        wait(120) { if !model.step.isEmpty { steps.insert(model.step) }; return !model.busy }
        check(model.banner == nil, "install: \(String(describing: model.banner))\n\(model.log.suffix(2000))")
        let framework = SystemCheck.d3dmetal(in: SystemCheck.crossoverOverride!)!
        let image = try D3DMetal(framework.appendingPathComponent("Versions/A/D3DMetal"))
        let intel = image.slices.contains { $0.architecture == "x86_64" }
        let arm = image.slices.contains { $0.architecture == "arm64" }
        check(model.log.contains("arch -x86_64") == (intel && SystemCheck.canLoadIntelCode()), "optional Intel probe")
        check(model.log.contains("arch -arm64") == arm, "native ARM probe")
        print("  steps: \(steps.sorted())")
        let installed = Bottles.list(in: bottles).first { $0.name == "E2E Bottle" }
        check(installed?.installed == true && installed?.globalMode == true && installed?.panel == false,
              "bottle after install: \(String(describing: installed))")
        check(installed.map(model.ownsInstall) == true, "installed from the app's root")
        check(exists(model.root.appendingPathComponent("BottleRuntime/build/runtime-msl-v1")), "prebuilt shaders")
        check(exists(model.root.appendingPathComponent("dist/crossover/FSR4 Panel.app/Contents/MacOS/FSR4 Panel")), "panel")
        let installedValues = Bottles.values(in: (try? String(contentsOf: conf, encoding: .utf8)) ?? "")
        if let framework = installedValues["FSR4_FRAMEWORK"] {
            check(FileManager.default.fileExists(atPath: framework + ".fsr4-original"),
                  "in-place backup next to \(framework)")
            check(installedValues["D3DMETAL_FRAMEWORK_PATH"] == nil, "no redirect key on CrossOver 26")
        }
        if let installed {
            check(!BottleInstaller(tools: URL(fileURLWithPath: tool)) { _ in }.isOutdated(installed), "a fresh install is current")
            model.restore(installed)
            wait(120) { !model.busy }
            check(model.banner?.style == .success, "restore: \(String(describing: model.banner))")
            check(Bottles.list(in: bottles).first { $0.name == "E2E Bottle" }?.installed == false, "bottle after restore")
            let restored = Bottles.values(in: (try? String(contentsOf: conf, encoding: .utf8)) ?? "")
            check(restored["FSR4_FRAMEWORK"] == nil, "framework key removed")
        }
        // Exercise the no-Rosetta path even on Macs that can run Intel code.
        var messages: [String] = []
        let installer = BottleInstaller(tools: URL(fileURLWithPath: tool), intelAvailable: false) { messages.append($0) }
        try installer.execute(.install(app: SystemCheck.crossoverOverride!, panel: true), bottle: conf)
        check(!messages.contains { $0.contains("arch -x86_64") }, "no Intel process without Rosetta")
        check(messages.contains { $0.contains("--verify") }, "signature validation still ran")
        check(messages.contains { $0.contains("arch -arm64") } == arm, "native probe without Rosetta")
        check(messages.contains { $0.contains("Skipping Intel") } == intel, "skipped probe logged")
        check(Bottles.bottle(conf: conf)?.panel == true, "install without Rosetta")
        try installer.execute(.restore, bottle: conf)
        check(Bottles.bottle(conf: conf)?.installed == false, "restore without Rosetta")
        print("  end to end: done (including simulated missing Rosetta)")
    }
}

if failures > 0 {
    print("installer tests: \(failures) failed")
    exit(1)
}
print("installer tests: ok")
