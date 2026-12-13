import AppKit
import SwiftUI

@main
struct FSR4MacApp: App {
    @NSApplicationDelegateAdaptor(AppDelegate.self) private var delegate
    @AppStorage("showMenuBarIcon") private var showMenuBarIcon = false
    @State private var showANRSetup = false
    @State private var model = InstallerModel()
    @State private var plugin = NotProtonController(library: NativeLibrary())
    @State private var confirmUninstall = false
    @State private var overrides = OverrideController()

    var body: some Scene {
        Window("FSR4Mac", id: "main") {
            ContentView(model: model, activity: delegate.activity, overrides: overrides, showANRSetup: $showANRSetup, plugin: plugin)
                .modifier(LauncherWindow(delegate: delegate))
                .onAppear { overrides.start() }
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
                .frame(minWidth: 600, minHeight: 560)
                .onReceive(NotificationCenter.default.publisher(for: NSApplication.didBecomeActiveNotification)) { _ in
                    // Pick up Xcode, CrossOver or bottles installed meanwhile.
                    overrides.syncRegistration()
                    if !model.busy { model.refresh() }
                }
        }
        .defaultSize(width: 640, height: 720)
        .windowResizability(.contentMinSize)
        .commands {
            CommandGroup(replacing: .newItem) {}
            CommandGroup(after: .appSettings) {
                Button("Copy Steam Launch Option") { plugin.library.copySteamOption() }
                    .disabled(!plugin.library.launch.ready)
                Button("Uninstall NotProton Plugin…") {
                    delegate.openLauncher?(id: "main")
                    confirmUninstall = true
                }
                .disabled(!plugin.canUninstall || plugin.busy || model.busy)
            }
            CommandGroup(after: .toolbar) {
                Toggle("Show FSR4Mac in Menu Bar", isOn: Binding(
                    get: { showMenuBarIcon },
                    set: { enabled in
                        showMenuBarIcon = enabled
                        delegate.updateStatusItem(enabled)
                    }
                ))
            }
            CommandMenu("MetalFX Overrides") {
                Button("Register FSR4Mac") { overrides.perform { try overrides.provider.register() } }
                    .disabled(overrides.registration != .missing)
                Button("Unregister") { overrides.perform { try overrides.provider.unregister() } }
                    .disabled(overrides.registration != .ours)
                Divider()
                if overrides.canMakeDefault {
                    Button("Make Default") { overrides.makeDefault() }
                } else {
                    Button("Clear Default") { overrides.perform { try overrides.provider.clearDefault() } }
                        .disabled(overrides.registration != .ours || overrides.current != .ours)
                }
                Divider()
                Button("Set Up ANR…") {
                    delegate.openLauncher?(id: "main")
                    showANRSetup = true
                }
                .disabled(showANRSetup || model.busy)
                Divider()
                Button("Show in Finder") { overrides.reveal() }
                    .disabled(overrides.registration == .missing)
            }
            CommandGroup(replacing: .help) {
                Link(String(localized: "FSR4Mac Guide"), destination: ContentView.guideURL)
            }
        }
    }
}

private struct LauncherWindow: ViewModifier {
    let delegate: AppDelegate
    @Environment(\.openWindow) private var openWindow

    func body(content: Content) -> some View {
        content.onAppear { delegate.openLauncher = openWindow }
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
    let activity = ActivityMonitor()
    private var installations: [UInt32: URL] = [:]
    private let scanner = GameActivityScanner()
    private var statusItem: NSStatusItem?
    private final class StatusDot: NSView {
        override func hitTest(_ point: NSPoint) -> NSView? { nil }
    }
    private var statusDot: StatusDot?

    private func monitorActivity() {
        // Keep polling when the launcher window closes and only the menu item remains.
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
                    updateIndicator()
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
        updateIndicator()
    }

    private func updateIndicator() {
        guard let button = statusItem?.button, let dot = statusDot else { return }
        let state = HookActivity.indicator(for: activity.hosts)
        dot.isHidden = state == nil
        let ring = state == .recent
        let color = state == .loaded ? NSColor.systemYellow : NSColor.systemGreen
        dot.layer?.backgroundColor = ring ? nil : color.cgColor
        dot.layer?.borderWidth = ring ? 1.5 : 0.5
        dot.layer?.borderColor = (ring ? color : NSColor.black.withAlphaComponent(0.35)).cgColor
        let summary = activity.hosts.map { host in
            let upscaling = host.secondsSinceFrame != nil || host.frameGeneration == nil ? host.message : nil
            return [host.displayName(titles: activity.titles), upscaling, host.frameGeneration?.message]
                .compactMap { $0 }.joined(separator: " · ")
        }.joined(separator: "\n")
        button.toolTip = summary.isEmpty ? "FSR4Mac" : summary
        button.setAccessibilityLabel(summary.isEmpty ? "FSR4Mac" : "FSR4Mac. " + summary)
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool {
        statusItem == nil
    }

    func updateStatusItem(_ enabled: Bool) {
        if !enabled {
            if let statusItem { NSStatusBar.system.removeStatusItem(statusItem) }
            statusDot = nil
            statusItem = nil
            return
        }
        guard statusItem == nil else { return }
        let item = NSStatusBar.system.statusItem(withLength: NSStatusItem.squareLength)
        item.button?.image = Self.menuBarIcon()
        if let button = item.button {
            // Keep the glyph a template so the system can adapt it to the wallpaper.
            let dot = StatusDot()
            dot.wantsLayer = true
            dot.layer?.cornerRadius = 3
            dot.translatesAutoresizingMaskIntoConstraints = false
            button.addSubview(dot)
            NSLayoutConstraint.activate([
                dot.widthAnchor.constraint(equalToConstant: 6),
                dot.heightAnchor.constraint(equalToConstant: 6),
                dot.centerXAnchor.constraint(equalTo: button.centerXAnchor, constant: 8),
                dot.centerYAnchor.constraint(equalTo: button.centerYAnchor, constant: button.isFlipped ? 5 : -5)
            ])
            statusDot = dot
        }
        item.button?.target = self
        item.button?.action = #selector(showLauncher)
        statusItem = item
        updateIndicator()
    }

    private static func menuBarIcon() -> NSImage {
        // Center the visible glyphs, excluding the font's ascent and descent padding.
        let size = NSSize(width: 20, height: 20)
        let image = NSImage(size: size, flipped: false) { _ in
            NSColor.black.setFill()
            for (text, bottom, height) in [("FSR", 11.0, 8.0), ("4", 0.0, 10.0)] {
                let font = NSFont.systemFont(ofSize: 32, weight: .heavy)
                let line = CTLineCreateWithAttributedString(NSAttributedString(string: text, attributes: [.font: font]))
                let bounds = CTLineGetBoundsWithOptions(line, .useGlyphPathBounds)
                let scale = min(size.width / bounds.width, height / bounds.height)
                guard let context = NSGraphicsContext.current?.cgContext else { return false }
                context.saveGState()
                context.translateBy(x: size.width / 2, y: bottom + height / 2)
                context.scaleBy(x: scale, y: scale)
                context.textMatrix = .identity
                context.textPosition = CGPoint(x: -bounds.midX, y: -bounds.midY)
                CTLineDraw(line, context)
                context.restoreGState()
            }
            return true
        }
        image.isTemplate = true
        return image
    }

    @objc private func showLauncher() {
        NSApp.activate()
        openLauncher?(id: "main")
    }

    /// `--snapshot <png>`: render the window once the checks finish, then quit
    /// (README screenshots; same option as the FSR 4 panel app).
    func applicationDidFinishLaunching(_ notification: Notification) {
        let arguments = CommandLine.arguments
        if !arguments.contains("--snapshot") {
            monitorActivity()
            updateStatusItem(UserDefaults.standard.bool(forKey: "showMenuBarIcon"))
        }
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
final class OverrideController {
    let provider = MetalFXOverride(support: .applicationSupportDirectory,
        runtime: Bundle.main.resourceURL!.appendingPathComponent("NativeRuntime"))
    private(set) var registration = MetalFXOverride.Entry.missing
    private(set) var current = MetalFXOverride.Entry.missing
    private(set) var failure: String?
    var pending: String?
    private var started = false

    var conflict: Bool {
        switch registration {
        case .blocked, .other: true
        case .missing, .ours, .previousCopy: false
        }
    }
    var canMakeDefault: Bool {
        started && !conflict && current != .blocked && !(current == .ours && registration == .ours)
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
