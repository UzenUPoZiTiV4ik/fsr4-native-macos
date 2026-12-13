// Run tests/installer/mfxswitch/test.sh with the path to a built installer app.
import Foundation
import MetalFX
import Darwin

let home = URL(fileURLWithPath: CommandLine.arguments[1])
let root = URL(fileURLWithPath: CommandLine.arguments[2]).resolvingSymlinksInPath()
let provider = MFXSwitch(support: home.appendingPathComponent("Library/Application Support"), runtime: root.deletingLastPathComponent().appendingPathComponent("MFXSwitch"), machineSupport: home.appendingPathComponent("Machine"))
let mode = NativeMode(rawValue: CommandLine.arguments[3])!
precondition(URL(fileURLWithPath: NSHomeDirectory()).resolvingSymlinksInPath().path == home.resolvingSymlinksInPath().path, "Home mismatch: \(NSHomeDirectory()) vs \(home.path)")
precondition(getenv("FSR4_ROOT") == nil)
if let route = ProcessInfo.processInfo.environment["TEST_STEAM_ROUTE"] {
    let plugin = route == "plugin"
    let folder = plugin ? home.appendingPathComponent(".local/share/fsr4-mac/notproton") : root
    setenv("FSR4_ROOT", folder.path, 1)
    setenv("FSR4_GLOBAL_MODE", "1", 1)
    if plugin { setenv("STEAM_COMPAT_APP_ID", "1903340", 1) }
    else { setenv("FSR4_STEAM_NATIVE", "1", 1); setenv("SteamAppId", "1091500", 1) }
    guard dlopen(root.appendingPathComponent("libfsr4hook.dylib").path, RTLD_NOW | RTLD_LOCAL) != nil
    else { fatalError(String(cString: dlerror())) }
    let host = HookActivity.snapshot().first { $0.id == getpid() }
    precondition(host?.indicator == .loaded)
    precondition(host?.steamRoute == (plugin ? .notProton : .native))
    precondition(host?.steamID == (plugin ? 1903340 : 1091500))
    print("Verified Steam hook identity: " + route)
    exit(0)
}
try provider.registerAtLaunch()
let metadata = provider.selection.appendingPathComponent("manifest.json")
let data = try Data(contentsOf: metadata)
let manifest = try JSONSerialization.jsonObject(with: data) as! [String: Any]
precondition(manifest["kind"] as? String == "manager")
precondition(manifest["overrides"] as? [String] == ["temporal-upscaling"])
let fg = home.appendingPathComponent("Library/Application Support/fsr4-native-macos")
let settings = fg.appendingPathComponent("dist/crossover/fg-settings.conf")
let runtime = fg.appendingPathComponent("ANR/current")
let withFG = CommandLine.arguments.contains("--fg")
if withFG {
    // Exercise routing only. No game frames or model data are needed.
    try FileManager.default.createDirectory(at: runtime, withIntermediateDirectories: true)
    try Data("{}".utf8).write(to: runtime.appendingPathComponent("manifest.json"))
    try FileManager.default.createDirectory(at: settings.deletingLastPathComponent(), withIntermediateDirectories: true)
    try Data("mode=anr3x\n".utf8).write(to: settings)
}
try provider.register()
let updated = try JSONSerialization.jsonObject(with: Data(contentsOf: metadata)) as! [String: Any]
precondition(updated["overrides"] as? [String] == (withFG ? ["temporal-upscaling", "frame-generation"] : ["temporal-upscaling"]))
precondition(provider.current == .ours && provider.registration == .ours)
try provider.setMode(mode)
let lib = provider.selection.appendingPathComponent("lib/libMFXSwitch.dylib")
let factory = class_getInstanceMethod(MTLFXTemporalScalerDescriptor.self, NSSelectorFromString("newTemporalScalerWithDevice:"))!
let original = method_getImplementation(factory)
guard let handle = dlopen(lib.path, RTLD_NOW | RTLD_LOCAL) else { fatalError(String(cString: dlerror())) }
let selected = unsafeBitCast(dlsym(handle, "fsr4_anr_selected_mode")!, to: (@convention(c) () -> Int32).self)
precondition(selected() == (withFG ? 2 : 0))
if withFG {
    let actual = URL(fileURLWithPath: String(cString: getenv("FSR4_ANR_RUNTIME")))
    precondition(actual.resolvingSymlinksInPath().path == runtime.resolvingSymlinksInPath().path, "\(actual.path) vs \(runtime.path)")
    let refresh = unsafeBitCast(dlsym(handle, "fsr4_anr_refresh_settings")!, to: (@convention(c) () -> Void).self)
    for (key, value) in [("anr", Int32(1)), ("metalfx", Int32(0))] {
        try Data("mode=\(key)\n".utf8).write(to: settings, options: .atomic)
        refresh()
        precondition(selected() == value)
    }
}
precondition(original != method_getImplementation(factory), "system mode must permit switching later")
precondition(String(cString: getenv("FSR4_ROOT")) == root.path)
if let profile = mode.profile {
    precondition(String(cString: getenv("FSR4_PROFILE")) == profile)
    precondition(String(cString: getenv("FSR4_VERSION")) == mode.version)
    if mode == .fullRG || mode == .liteRG { precondition(String(cString: getenv("FSR4_LOSSY_GRID")) == "1") }
} else {
    precondition(getenv("FSR4_PROFILE") == nil)
}
try provider.unregister()
print("MFXSwitch: \(mode.rawValue) passed")
