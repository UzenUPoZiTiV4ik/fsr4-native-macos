import AppKit
import Observation

struct Banner: Equatable {
    enum Style { case success, failure, info }

    let style: Style
    let title: String
    let message: String
    var showAppManagement = false
}

@MainActor
@Observable
final class InstallerModel {
    private(set) var requirements: [Requirement] = []
    private(set) var frameworkDetail: String?
    private(set) var hasMultipleApps = false
    /// The CrossOver app that opens the bottles.
    private(set) var crossover: URL?
    private(set) var bottles: [Bottle] = []
    /// Bottles that still run the files of another FSR4Mac version.
    private(set) var outdated: Set<Bottle.ID> = []
    private(set) var checking = false
    var selectedID: String? = nil
    var panel = false

    /// Title of the running action and its current step; nil when idle.
    private(set) var activity: String? = nil
    private(set) var step = ""
    var banner: Banner? = nil
    private(set) var log = ""
    var showLog = false

    let root = Payload.installRoot
    let payload: BundledPayload?
    private var runStart: String.Index?
    private var extraBottleConfigs: [URL] = []

    private let checkBottle: @Sendable () -> [Requirement]

    init(payload: BundledPayload? = Payload.bundled(),
         checkBottle: @escaping @Sendable () -> [Requirement] = SystemCheck.bottleRequirements) {
        self.checkBottle = checkBottle
        self.payload = payload
    }

    var selected: Bottle? { bottles.first { $0.id == selectedID } }
    var requirementsMet: Bool { !requirements.isEmpty && requirements.allSatisfy(\.ok) }
    var busy: Bool { activity != nil || checking }
    var canInstall: Bool { payload != nil && selected != nil && !busy }
    var logURL: URL { root.appendingPathComponent("dist/crossover/hook.log") }
    var panelApp: URL { root.appendingPathComponent("dist/crossover/FSR4 Panel.app") }

    // MARK: State

    func refresh() {
        guard !checking else { return }
        checking = true
        let recheck = !requirements.isEmpty && !requirementsMet
        Task.detached(priority: .userInitiated) { [checkBottle] in
            let requirements = recheck ? checkBottle() : []
            let apps = SystemCheck.crossoverApps
            let detail = SystemCheck.installCandidates(apps).lazy.compactMap(SystemCheck.frameworkDetail).first
            let crossover = SystemCheck.installCandidates(apps).first
            let bottles = Bottles.list(apps: apps)
            await MainActor.run {
                self.requirements = requirements
                self.frameworkDetail = detail
                self.hasMultipleApps = apps.count > 1
                self.crossover = crossover
                self.apply(bottles)
                self.checking = false
            }
        }
    }

    private func reloadBottles() { apply(Bottles.list()) }

    private func findOutdated() {
        guard let payload else { return }
        let own = bottles.filter(ownsInstall)
        Task.detached(priority: .utility) {
            let installer = BottleInstaller(tools: payload.tools, intelAvailable: false) { _ in }
            let outdated = Set(own.filter(installer.isOutdated).map(\.id))
            await MainActor.run { self.outdated = outdated }
        }
    }

    private func apply(_ list: [Bottle]) {
        let previous = selectedID
        let added = extraBottleConfigs.compactMap(Bottles.bottle(conf:))
        var seen: Set<String> = []
        bottles = (list + added).filter { seen.insert($0.conf.resolvingSymlinksInPath().path).inserted }
        if selected == nil {
            selectedID = (bottles.first(where: \.installed) ?? bottles.first)?.id
        }
        if selectedID != previous { syncOptions() }
        findOutdated()
    }

    /// Shows the selected bottle's panel setting.
    func syncOptions() {
        panel = selected.map { $0.installed && $0.panel } ?? false
    }

    func ownsInstall(_ bottle: Bottle) -> Bool {
        guard let path = bottle.root else { return false }
        // crossover_fsr4.py writes FSR4_ROOT with symlinks resolved.
        return URL(fileURLWithPath: path).resolvingSymlinksInPath().path == root.resolvingSymlinksInPath().path
    }

    // MARK: Actions

    func install() {
        guard canInstall, let bottle = selected else { return }
        banner = nil
        checking = true
        Task.detached(priority: .userInitiated) { [checkBottle] in
            let checks = checkBottle()
            await MainActor.run {
                self.checking = false
                guard self.selectedID == bottle.id, !self.busy else { return }
                self.requirements = checks
                guard self.requirementsMet else { return }
                self.installChecked(bottle)
            }
        }
    }

    private func installChecked(_ bottle: Bottle) {
        guard let app = requirements.first?.location else { return }
        runInstaller(String(localized: "Installing into “\(bottle.name)”"), bottle, .install(app: app, panel: panel)) { [weak self] ok in
            if !ok { self?.reportFailure(String(localized: "Installation failed")) }
        }
    }

    func restore(_ bottle: Bottle) {
        guard !busy, payload != nil else { return }
        runInstaller(String(localized: "Removing from “\(bottle.name)”"), bottle, .restore) { [weak self] ok in
            guard let self else { return }
            if ok {
                self.banner = Banner(style: .success, title: String(localized: "FSR 4 is removed from “\(bottle.name)”"),
                                     message: String(localized: "The bottle uses CrossOver's own D3DMetal again from its next launch."))
            } else {
                self.reportFailure(String(localized: "Removal failed"))
            }
        }
    }

    func fix(_ fix: Requirement.Fix, for requirement: Requirement) {
        guard !busy else { return }
        switch fix {
        case .open(let url):
            NSWorkspace.shared.open(url)
        case .chooseCrossOver:
            chooseCrossOver()
        }
    }

    /// Picks the CrossOver.app to copy D3DMetal from, wherever it is and
    /// whatever it is called. Remembered until that app is gone.
    func chooseCrossOver() {
        let panel = NSOpenPanel()
        panel.message = String(localized: "Choose the CrossOver app you start your games with.")
        panel.prompt = String(localized: "Choose")
        panel.allowedContentTypes = [.applicationBundle]
        panel.canChooseDirectories = false
        panel.treatsFilePackagesAsDirectories = false
        panel.directoryURL = (SystemCheck.crossoverApps.first?.deletingLastPathComponent())
            ?? URL(fileURLWithPath: "/Applications")
        guard panel.runModal() == .OK, let app = panel.url else { return }
        guard SystemCheck.isCrossOver(app) else {
            banner = Banner(style: .failure, title: String(localized: "Not a CrossOver app"),
                            message: String(localized: "\(app.lastPathComponent) has no CrossOver inside. Choose CrossOver.app or its renamed copy."))
            return
        }
        SystemCheck.chosenCrossOver = app
        refresh()
    }

    func chooseBottle() -> Bottle? {
        let panel = NSOpenPanel()
        panel.message = String(localized: "Choose the bottle folder containing cxbottle.conf, including on an external disk.")
        panel.prompt = String(localized: "Choose")
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        panel.directoryURL = URL(fileURLWithPath: "/Volumes")
        guard panel.runModal() == .OK, let folder = panel.url else { return nil }
        let conf = folder.appendingPathComponent("cxbottle.conf")
        guard let bottle = Bottles.bottle(conf: conf) else {
            banner = Banner(style: .failure, title: String(localized: "Not a CrossOver bottle"),
                            message: String(localized: "The selected folder has no readable cxbottle.conf."))
            return nil
        }
        extraBottleConfigs.append(conf)
        reloadBottles()
        selectedID = bottles.first { $0.conf.resolvingSymlinksInPath() == bottle.conf.resolvingSymlinksInPath() }?.id
        syncOptions()
        return selected
    }

    func openPanel() { NSWorkspace.shared.open(panelApp) }
    func openLog() { NSWorkspace.shared.open(logURL) }
    func revealFolder() { NSWorkspace.shared.activateFileViewerSelecting([root]) }
    func copyLog() {
        NSPasteboard.general.clearContents()
        NSPasteboard.general.setString(log, forType: .string)
    }

    // MARK: Running commands

    private func begin(_ title: String) {
        banner = nil
        activity = title
        step = ""
        if !log.isEmpty { log += "\n" }
        runStart = log.endIndex
    }

    private func runInstaller(_ title: String, _ bottle: Bottle, _ operation: BottleInstaller.Operation,
                              completion: @escaping @MainActor (Bool) -> Void) {
        guard let payload else { return }
        begin(title)
        appendLog("\(title) · \(bottle.conf.path)\n")
        Task.detached(priority: .userInitiated) {
            let installer = BottleInstaller(tools: payload.tools) { line in
                DispatchQueue.main.async {
                    self.appendLog(line + "\n")
                    if line.hasPrefix("+ "), let next = Self.describe(line.dropFirst(2)) { self.step = next }
                }
            }
            let result = Result { try installer.execute(operation, bottle: bottle.conf) }
            await MainActor.run {
                self.activity = nil
                self.step = ""
                self.reloadBottles()
                switch result {
                case .success: completion(true)
                case .failure(let error):
                    self.appendLog(error.localizedDescription + "\n")
                    if error is FrameworkAccessError {
                        self.banner = Banner(style: .failure,
                            title: String(localized: "Can’t update CrossOver"),
                            message: String(localized: "Quit CrossOver. In System Settings → Privacy & Security → App Management, allow FSR4Mac to update apps. Reopen FSR4Mac and try again. If it’s already allowed, check that you can write to the selected CrossOver app."),
                            showAppManagement: true)
                    } else {
                        completion(false)
                    }
                }
            }
        }
    }

    private func appendLog(_ text: String) {
        log += text
        // Keep the text view responsive: drop the oldest output past ~400 KB.
        if log.utf8.count > 400_000 {
            log = String(log.suffix(300_000))
            runStart = nil
        }
    }

    private func reportFailure(_ title: String) {
        let output = runStart.map { String(log[$0...]) } ?? log
        let last = output.split(separator: "\n").last { !$0.trimmingCharacters(in: .whitespaces).isEmpty }
        banner = Banner(style: .failure, title: title,
                        message: last.map { String($0.prefix(300)) } ?? String(localized: "See the log for details."))
        showLog = true
    }

    /// Friendly name of an installer step from its "+ command" echo.
    static func describe(_ command: Substring) -> String? {
        if command.contains("dlopen_test") { return String(localized: "Testing the hook…") }
        if command.contains("D3DMetal") { return String(localized: "Patching D3DMetal…") }
        return nil
    }

    /// Whether a bottle is open; its settings are only read at start.
    func bottleRunning() async -> Bool {
        await Task.detached { SystemCheck.bottleRunning() }.value
    }
}
