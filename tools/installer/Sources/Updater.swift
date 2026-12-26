// SPDX-License-Identifier: MIT
// Finds, checks and installs new versions of FSR4Mac. The app is not notarized,
// so macOS cannot vouch for a download. Every update carries a signature made
// with the release key, and the app accepts nothing without it.
import AppKit
import CryptoKit
import Darwin
import Foundation
import Observation

struct AppVersion: Comparable, Sendable {
    private let parts: [Int]

    init?(_ text: String) {
        let numbers = text.split(separator: ".", omittingEmptySubsequences: false).map { Int($0) }
        guard !numbers.isEmpty, numbers.allSatisfy({ ($0 ?? -1) >= 0 }) else { return nil }
        parts = numbers.compactMap { $0 }
    }

    private func part(_ index: Int) -> Int { index < parts.count ? parts[index] : 0 }

    static func == (left: Self, right: Self) -> Bool { !(left < right) && !(right < left) }

    static func < (left: Self, right: Self) -> Bool {
        for index in 0..<max(left.parts.count, right.parts.count) where left.part(index) != right.part(index) {
            return left.part(index) < right.part(index)
        }
        return false
    }
}

/// The signed description of a published version.
struct AppRelease: Codable, Equatable, Sendable {
    let bundleID: String
    let version: String
    let minimumSystem: String
    let archive: URL
    let size: Int
    let sha256: String
    let notes: URL
}

enum UpdateError: LocalizedError, Equatable {
    case unavailable, untrusted, damaged, notInstalled, denied, failed(String)

    var errorDescription: String? {
        switch self {
        case .unavailable: String(localized: "Could not check for updates. Check your internet connection.")
        case .untrusted: String(localized: "The update has no valid signature, so it was not installed.")
        case .damaged: String(localized: "The update was damaged during download. Try again.")
        case .notInstalled: String(localized: "Move FSR4Mac to Applications to update it.")
        case .denied: String(localized: "macOS did not let FSR4Mac replace itself. Allow it in App Management or download the new version.")
        case .failed(let reason): String(localized: "Could not install the update: \(reason)")
        }
    }
}

struct UpdateSource: Sendable {
    let feed: URL
    let key: Data
    let bundleID: String
    let current: AppVersion

    private struct Envelope: Decodable { let payload: Data, signature: Data }

    /// Nil in development builds and forks, which have no update feed.
    static func bundled(in bundle: Bundle = .main) -> Self? {
        func value(_ name: String) -> String? { bundle.object(forInfoDictionaryKey: name) as? String }
        guard let feed = value("FSR4UpdateFeed").flatMap(URL.init(string:)),
              let key = value("FSR4UpdateKey").flatMap({ Data(base64Encoded: $0) }),
              let bundleID = bundle.bundleIdentifier,
              let current = value("CFBundleShortVersionString").flatMap(AppVersion.init) else { return nil }
        return Self(feed: feed, key: key, bundleID: bundleID, current: current)
    }

    /// The published version if it is newer than this app and runs on this Mac.
    func newest() async throws -> AppRelease? {
        let request = URLRequest(url: feed, cachePolicy: .reloadIgnoringLocalCacheData, timeoutInterval: 20)
        guard let (data, response) = try? await URLSession.shared.data(for: request), Self.succeeded(response) else {
            throw UpdateError.unavailable
        }
        return try newest(in: data)
    }

    func newest(in data: Data) throws -> AppRelease? {
        guard let envelope = try? JSONDecoder().decode(Envelope.self, from: data),
              let key = try? Curve25519.Signing.PublicKey(rawRepresentation: key),
              key.isValidSignature(envelope.signature, for: envelope.payload),
              let release = try? JSONDecoder().decode(AppRelease.self, from: envelope.payload),
              release.bundleID == bundleID, let version = AppVersion(release.version) else { throw UpdateError.untrusted }
        let system = ProcessInfo.processInfo.operatingSystemVersion
        guard version > current, let minimum = AppVersion(release.minimumSystem),
              minimum <= AppVersion("\(system.majorVersion).\(system.minorVersion).\(system.patchVersion)")! else { return nil }
        return release
    }

    static func succeeded(_ response: URLResponse) -> Bool {
        (response as? HTTPURLResponse).map { $0.statusCode == 200 } ?? response.url?.isFileURL ?? false
    }
}

/// Replaces an installed app with a verified release.
struct UpdateInstaller: Sendable {
    let app: URL

    private final class DownloadProgress: NSObject, URLSessionTaskDelegate, @unchecked Sendable {
        private let report: @Sendable (Double) -> Void
        private var observation: NSKeyValueObservation?

        init(report: @escaping @Sendable (Double) -> Void) { self.report = report }

        func urlSession(_ session: URLSession, didCreateTask task: URLSessionTask) {
            observation = task.progress.observe(\.fractionCompleted) { [report] progress, _ in report(progress.fractionCompleted) }
        }
    }

    /// A disk image and a quarantined copy are read-only. There is nothing to replace there.
    func checkLocation() throws {
        let readOnly = try? app.resourceValues(forKeys: [.volumeIsReadOnlyKey]).volumeIsReadOnly
        guard readOnly != true, !app.path.contains("/AppTranslocation/") else { throw UpdateError.notInstalled }
    }

    func install(_ release: AppRelease, progress: @escaping @Sendable (Double) -> Void) async throws {
        try checkLocation()
        // The new copy must be on the same disk to take the app's place in one step.
        guard let folder = try? FileManager.default.url(for: .itemReplacementDirectory, in: .userDomainMask,
                                                        appropriateFor: app, create: true) else { throw UpdateError.denied }
        defer { try? FileManager.default.removeItem(at: folder) }
        let archive = folder.appendingPathComponent("update.zip")
        guard let (download, response) = try? await URLSession.shared.download(
            for: URLRequest(url: release.archive, cachePolicy: .reloadIgnoringLocalCacheData),
            delegate: DownloadProgress(report: progress)), UpdateSource.succeeded(response) else { throw UpdateError.unavailable }
        do { try FileManager.default.moveItem(at: download, to: archive) }
        catch { throw UpdateError.failed(error.localizedDescription) }
        try replace(with: unpack(archive, release: release, in: folder))
    }

    func unpack(_ archive: URL, release: AppRelease, in folder: URL) throws -> URL {
        guard let data = try? Data(contentsOf: archive, options: .mappedIfSafe), data.count == release.size,
              SHA256.hash(data: data).map({ String(format: "%02x", $0) }).joined() == release.sha256 else { throw UpdateError.damaged }
        let contents = folder.appendingPathComponent("contents")
        guard runCommand("/usr/bin/ditto", ["-x", "-k", archive.path, contents.path]).ok,
              let items = try? FileManager.default.contentsOfDirectory(at: contents, includingPropertiesForKeys: [.isSymbolicLinkKey]),
              let copy = items.first, items.count == 1, copy.pathExtension == "app",
              (try? copy.resourceValues(forKeys: [.isSymbolicLinkKey]).isSymbolicLink) == false,
              let info = NSDictionary(contentsOf: copy.appendingPathComponent("Contents/Info.plist")),
              info["CFBundleIdentifier"] as? String == release.bundleID,
              info["CFBundleShortVersionString"] as? String == release.version,
              runCommand("/usr/bin/codesign", ["--verify", "--deep", "--strict", copy.path]).ok else { throw UpdateError.damaged }
        return copy
    }

    /// Swaps both copies in one step, so an interrupted update leaves a working app.
    func replace(with copy: URL) throws {
        guard renamex_np(copy.path, app.path, UInt32(RENAME_SWAP)) != 0 else { return }
        let code = errno
        if code == EPERM || code == EACCES { throw UpdateError.denied }
        throw UpdateError.failed(String(cString: strerror(code)))
    }

    /// Opens the new copy after this process exits.
    func relaunchAfterExit() throws {
        let process = Process()
        process.executableURL = URL(fileURLWithPath: "/bin/sh")
        process.arguments = ["-c", "while kill -0 \"$1\" 2>/dev/null; do sleep 0.2; done; exec /usr/bin/open \"$2\"",
                             "sh", String(getpid()), app.path]
        do { try process.run() } catch { throw UpdateError.failed(error.localizedDescription) }
    }
}

@MainActor
@Observable
final class AppUpdater {
    enum State: Equatable {
        case idle, checking, upToDate
        case available(AppRelease)
        case downloading(AppRelease, Double)
        case failed(UpdateError)
    }

    static let downloads = URL(string: "https://github.com/UzenUPoZiTiV4ik/fsr4-native-macos/releases/latest")!
    private static let preference = "checksForUpdates"

    private(set) var state = State.idle
    private let source: UpdateSource?
    private let installer: UpdateInstaller
    private let defaults: UserDefaults

    init(source: UpdateSource? = .bundled(), app: URL = Bundle.main.bundleURL, defaults: UserDefaults = .standard) {
        self.source = source
        self.defaults = defaults
        installer = UpdateInstaller(app: app.resolvingSymlinksInPath())
        automatic = defaults.object(forKey: Self.preference) as? Bool ?? true
    }

    var automatic: Bool {
        didSet { defaults.set(automatic, forKey: Self.preference) }
    }

    var canCheck: Bool {
        guard source != nil else { return false }
        switch state {
        case .checking, .downloading: return false
        case .idle, .upToDate, .available, .failed: return true
        }
    }

    /// Checks now and then once a day while the app stays open.
    func watch() {
        guard source != nil else { return }
        Task { [weak self] in
            while !Task.isCancelled {
                guard let self else { return }
                if automatic { await check(quietly: true) }
                try? await Task.sleep(for: .seconds(24 * 60 * 60))
            }
        }
    }

    /// A quiet check only speaks up when there is an update.
    func check(quietly: Bool) async {
        guard let source, canCheck else { return }
        let previous = state
        if !quietly { state = .checking }
        let next: State
        do {
            if let release = try await source.newest() {
                next = .available(release)
            } else {
                next = quietly ? .idle : .upToDate
            }
        } catch {
            next = quietly ? previous : .failed(error as? UpdateError ?? .unavailable)
        }
        // An update may have started while the request was running.
        if case .downloading = state { return }
        state = next
    }

    func dismiss() {
        if case .downloading = state { return }
        state = .idle
    }

    func install(_ release: AppRelease) async {
        if case .downloading = state { return }
        state = .downloading(release, 0)
        do {
            try await installer.install(release) { fraction in
                Task { @MainActor in
                    if case .downloading = self.state { self.state = .downloading(release, fraction) }
                }
            }
            try installer.relaunchAfterExit()
            NSApp.terminate(nil)
        } catch {
            state = .failed(error as? UpdateError ?? .failed(error.localizedDescription))
        }
    }
}
