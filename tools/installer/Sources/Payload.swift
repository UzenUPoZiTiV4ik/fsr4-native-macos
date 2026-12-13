import Foundation

struct BundledPayload: Sendable {
    let version: String
    let installer: URL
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
        guard let tool = bundle.resourceURL?.appendingPathComponent("CrossOver/fsr4-bottle"),
              FileManager.default.isExecutableFile(atPath: tool.path),
              let version = bundle.object(forInfoDictionaryKey: "CFBundleShortVersionString") as? String else { return nil }
        return BundledPayload(version: "v" + version, installer: tool)
    }
}
