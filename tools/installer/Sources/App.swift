import AppKit
import ServiceManagement
import SwiftUI

@main
struct FSR4MacApp: App {
    @NSApplicationDelegateAdaptor(AppDelegate.self) private var delegate
    @Environment(\.openWindow) private var openWindow
    @State private var showANRSetup = false
    @State private var model = InstallerModel()
    @State private var plugin = NotProtonController(library: NativeLibrary())
    @State private var confirmUninstall = false
    private var updater: AppUpdater { delegate.updater }
    private var overrides: MFXSwitchController { delegate.overrides }

    var body: some Scene {
        let _ = delegate.openLauncher = openWindow
        Window("FSR4Mac", id: "main") {
            ContentView(model: model, activity: delegate.activity, overrides: overrides, showANRSetup: $showANRSetup, plugin: plugin, updater: updater)
                .onChange(of: delegate.activity.hosts.map(\.session), initial: true) {
                    plugin.library.refreshConfirmations()
                }
                .onChange(of: plugin.library.notProtonGames, initial: true) { _, games in
                    delegate.updateGameTitles(games)
                }
                .alert("Uninstall the NotProton plugin?", isPresented: $confirmUninstall) {
                    Button("Uninstall", role: .destructive) { plugin.change(remove: true) }
                    Button("Cancel", role: .cancel) {}
                } message: {
                    Text("This removes the FSR 4 plugin for all NotProton games. Your games and NotProton will stay installed.")
                }
                // A launcher should stay small. This also shrinks windows saved by older versions.
                .frame(minWidth: 440, maxWidth: 560, minHeight: 340, maxHeight: 720)
                .onReceive(NotificationCenter.default.publisher(for: NSApplication.didBecomeActiveNotification)) { _ in
                    // Pick up CrossOver or bottles installed meanwhile.
                    if !model.busy { model.refresh() }
                }
        }
        .defaultLaunchBehavior(.suppressed)
        .restorationBehavior(.disabled)
        .defaultSize(width: 440, height: 420)
        .windowResizability(.contentSize)
        .windowToolbarStyle(.unified(showsTitle: false))
        .commands {
            CommandGroup(replacing: .newItem) {}
            CommandGroup(after: .appInfo) {
                Button("Check for Updates…") {
                    delegate.openLauncher?(id: "main")
                    Task { await updater.check(quietly: false) }
                }
                .disabled(!updater.canCheck)
            }
            CommandGroup(after: .appSettings) {
                Toggle("Check for Updates Automatically", isOn: Bindable(updater).automatic)
                Toggle("Launch at Login", isOn: Binding(
                    get: { delegate.login.enabled },
                    set: { delegate.login.setEnabled($0) }
                ))
                Divider()
                Button("Copy Steam Launch Option") { plugin.library.copySteamOption() }
                    .disabled(!plugin.library.launch.ready)
                Button("Uninstall NotProton Plugin…") {
                    delegate.openLauncher?(id: "main")
                    confirmUninstall = true
                }
                .disabled(!plugin.canUninstall || plugin.busy || model.busy)
                Divider()
                Menu("MFXSwitch") {
                    if overrides.isDefault {
                        Text("FSR4Mac Is the Default")
                    } else {
                        Button("Make Default") {
                            if case .other = overrides.provider.current {
                                delegate.openLauncher?(id: "main")
                            }
                            overrides.makeDefault()
                        }
                        .disabled(!overrides.canMakeDefault)
                    }
                    Button("Unregister from MFXSwitch") {
                        overrides.perform { try overrides.provider.unregister() }
                    }
                    .disabled(overrides.registration != .ours)
                }
                Button("Set Up ANR…") {
                    delegate.openLauncher?(id: "main")
                    showANRSetup = true
                }
                .disabled(showANRSetup || model.busy)
            }
            CommandGroup(replacing: .help) {
                Link(String(localized: "FSR4Mac Guide"), destination: ContentView.guideURL)
            }
        }
    }
}

@MainActor
@Observable
final class LoginItem {
    private(set) var enabled = SMAppService.mainApp.status == .enabled

    func refresh() {
        enabled = SMAppService.mainApp.status == .enabled
    }

    func setEnabled(_ value: Bool) {
        let service = SMAppService.mainApp
        defer { refresh() }
        do {
            if !value {
                try service.unregister()
            } else if service.status != .requiresApproval {
                try service.register()
            }
            if value && service.status == .requiresApproval {
                SMAppService.openSystemSettingsLoginItems()
            }
        } catch {
            if value && service.status == .requiresApproval {
                SMAppService.openSystemSettingsLoginItems()
            } else {
                NSAlert(error: error).runModal()
            }
        }
    }
}

@MainActor
@Observable
final class ActivityMonitor {
    var hosts: [HookActivity] = []
    var titles: [String: String] = [:]
}

@MainActor
final class AppDelegate: NSObject, NSApplicationDelegate {
    var openLauncher: OpenWindowAction?
    let login = LoginItem()
    let overrides = MFXSwitchController()
    let activity = ActivityMonitor()
    let updater = AppUpdater()
    private var installations: [UInt32: URL] = [:]
    private let scanner = GameActivityScanner()

    private func monitorActivity() {
        // Keep polling when the launcher window closes. A game may confirm its Steam setup later.
        Task { [weak self] in
            while !Task.isCancelled {
                guard let scanner = self?.scanner, let folders = self?.installations else { return }
                let hosts = await scanner.snapshot(installations: folders)
                guard let self else { return }
                if hosts != activity.hosts {
                    for host in hosts where host.steamRoute != nil && !activity.hosts.contains(where: {
                        $0.id == host.id && $0.steamID == host.steamID && $0.steamRoute == host.steamRoute
                    }) {
                        let launch = NativeLaunch(contents: Bundle.main.bundleURL.appendingPathComponent("Contents"), mode: .full)
                        host.rememberSteamSetup(options: launch.steamOptions)
                    }
                    activity.hosts = hosts
                }
                try? await Task.sleep(for: .seconds(1))
            }
        }
    }

    func updateGameTitles(_ games: [NotProtonGame]) {
        installations = Dictionary(uniqueKeysWithValues: games.compactMap { game in
            UInt32(game.id).map { ($0, game.installation) }
        })
        activity.titles = Dictionary(uniqueKeysWithValues: games.map { ($0.id, $0.name) })
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool {
        false
    }

    func applicationDidBecomeActive(_ notification: Notification) {
        login.refresh()
        overrides.syncRegistration()
    }

    func applicationShouldHandleReopen(_ sender: NSApplication, hasVisibleWindows flag: Bool) -> Bool {
        openLauncher?(id: "main")
        return false
    }

    /// `--snapshot <png>`: render the window once the checks finish, then quit
    /// (README screenshots; same option as the FSR 4 panel app).
    func applicationDidFinishLaunching(_ notification: Notification) {
        let arguments = CommandLine.arguments
        let event = NSAppleEventManager.shared().currentAppleEvent
        let atLogin = event?.eventID == kAEOpenApplication &&
            event?.paramDescriptor(forKeyword: keyAEPropData)?.enumCodeValue == keyAELaunchedAsLogInItem
        overrides.start()
        if !arguments.contains("--snapshot") {
            monitorActivity()
            updater.watch()
        }
        if atLogin {
            // The window normally supplies Steam metadata. Avoid scanning for DLSS at login.
            Task {
                let games = await Task.detached(priority: .utility) {
                    NativeGames.notProtonGames(scanForDLSS: false)
                }.value
                updateGameTitles(games)
            }
            return
        }
        openLauncher?(id: "main")
        guard let index = arguments.firstIndex(of: "--snapshot"), index + 1 < arguments.count else { return }
        let path = arguments[index + 1]
        DispatchQueue.main.asyncAfter(deadline: .now() + 4) {
            // The frame view includes the window background behind the content.
            guard let content = NSApp.windows.first(where: \.isVisible)?.contentView,
                  let view = content.superview ?? Optional(content),
                  let bitmap = view.bitmapImageRepForCachingDisplay(in: view.bounds) else { exit(1) }
            view.cacheDisplay(in: view.bounds, to: bitmap)
            let written = (try? bitmap.representation(using: .png, properties: [:])?.write(to: URL(fileURLWithPath: path))) != nil
            exit(written ? 0 : 1)
        }
    }
}

@MainActor
@Observable
final class MFXSwitchController {
    let provider = MFXSwitch(support: .applicationSupportDirectory,
        runtime: Bundle.main.resourceURL!.appendingPathComponent("MFXSwitch"))
    private(set) var registration = MFXSwitch.Entry.missing
    private(set) var current = MFXSwitch.Entry.missing
    private(set) var failure: String?
    var pending: String?
    private var started = false

    var conflict: Bool {
        switch registration {
        case .blocked, .other: true
        case .missing, .ours, .previousCopy: false
        }
    }
    var isDefault: Bool { current == .ours && registration == .ours }
    var canMakeDefault: Bool {
        started && !conflict && current != .blocked && !isDefault
    }

    func start() {
        guard !started else { return }
        started = true
        if CommandLine.arguments.contains("--snapshot") { refresh(); return }
        perform { try provider.registerAtLaunch() }
    }

    func syncRegistration() {
        guard started, !CommandLine.arguments.contains("--snapshot"), provider.registration == .ours
        else { refresh(); return }
        perform { try provider.register() }
    }

    func refresh() {
        registration = provider.registration
        current = provider.current
    }

    func perform(_ action: () throws -> Void) {
        do { try action(); failure = nil }
        catch { failure = error.localizedDescription }
        refresh()
    }

    func makeDefault(replacing approved: String? = nil) {
        refresh()
        if approved == nil, case .other(let path) = current {
            pending = path
            return
        }
        perform {
            if registration == .missing { try provider.register() }
            try provider.makeDefault(replacing: approved)
        }
    }

    func reveal() {
        NSWorkspace.shared.activateFileViewerSelecting([provider.provider])
    }
}
