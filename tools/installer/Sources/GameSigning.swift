import Foundation
import Security

/// Compatibility with our separately signed hook. This is a read-only
/// preflight, not a trust decision or a guarantee of MetalFX activation.
enum GameSigning: Equatable, Sendable {
    case unknown, ordinary, hardenedWithExceptions
    case blocked(hardened: Bool, missing: [String])

    static let dyld = "com.apple.security.cs.allow-dyld-environment-variables"
    static let libraries = "com.apple.security.cs.disable-library-validation"

    var unsupported: Bool {
        if case .blocked = self { return true }
        return false
    }

    static func evaluate(flags: SecCodeSignatureFlags, entitlements: NSDictionary) -> Self {
        let hardened = flags.contains(.runtime)
        let validation = flags.contains(.libraryValidation)
        var missing: [String] = []
        if hardened && entitlements[dyld] as? Bool != true { missing.append(dyld) }
        if (hardened || validation) && entitlements[libraries] as? Bool != true { missing.append(libraries) }
        if !missing.isEmpty { return .blocked(hardened: hardened, missing: missing) }
        return hardened ? .hardenedWithExceptions : .ordinary
    }

    static func inspect(_ executable: URL) -> Self {
        // Security selects the native slice of a universal binary in this arm64 process.
        var code: SecStaticCode?
        guard SecStaticCodeCreateWithPath(executable as CFURL, [], &code) == errSecSuccess,
              let code else { return .unknown }
        var info: CFDictionary?
        guard SecCodeCopySigningInformation(code, SecCSFlags(rawValue: kSecCSSigningInformation), &info) == errSecSuccess,
              let dict = info as NSDictionary?, let flags = dict[kSecCodeInfoFlags] as? NSNumber else { return .unknown }
        return evaluate(flags: SecCodeSignatureFlags(rawValue: flags.uint32Value), entitlements: dict[kSecCodeInfoEntitlementsDict] as? NSDictionary ?? [:])
    }
}
