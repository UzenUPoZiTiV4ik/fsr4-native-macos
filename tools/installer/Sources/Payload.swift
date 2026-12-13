import Foundation

struct BundledPayload: Sendable {
    let version: String
    let tools: URL
}

enum Payload {
    /// Set FSR4_INSTALLER_ROOT to use another folder (used by tests).
    static var installRoot: URL {
        if let custom = ProcessInfo.processInfo.environment["FSR4_INSTALLER_ROOT"], !custom.isEmpty {
            return URL(fileURLWithPath: custom)
        }
        return FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent("Library/Application Support/fsr4-native-macos")
    }

    static func bundled(in bundle: Bundle = .main) -> BundledPayload? {
        guard let tools = bundle.resourceURL?.appendingPathComponent("CrossOver"),
              FileManager.default.fileExists(atPath: tools.appendingPathComponent("FSR4 Panel.app").path),
              let version = bundle.object(forInfoDictionaryKey: "CFBundleShortVersionString") as? String else { return nil }
        return BundledPayload(version: "v" + version, tools: tools)
    }
}
