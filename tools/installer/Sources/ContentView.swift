import AppKit
import SwiftUI

struct ContentView: View {
    @Environment(\.colorScheme) private var colorScheme
    @Bindable var model: InstallerModel
    let activity: ActivityMonitor
    @Bindable var overrides: MFXSwitchController
    @Binding var showANRSetup: Bool
    let plugin: NotProtonController
    let updater: AppUpdater
    private var library: NativeLibrary { plugin.library }
    @AppStorage("launcherSection") private var savedSection = ""
    @State private var setup: LibraryItem?
    @State private var launchGuide: NotProtonGame?
    @State private var confirmRunning: Bottle?
    @State private var confirmRemove: Bottle?

    static var guideURL: URL {
        let russian = Locale.preferredLanguages.first?.hasPrefix("ru") == true
        return URL(string: russian
            ? "https://github.com/UzenUPoZiTiV4ik/fsr4-native-macos/blob/main/docs/GUIDE.md"
            : "https://github.com/UzenUPoZiTiV4ik/fsr4-native-macos#readme")!
    }

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 2) {
                notices
                ForEach(activity.hosts) { ActivityRow(host: $0, titles: activity.titles) }
                setupRows
                ForEach(sectionItems) { libraryRow($0) }
                notProtonOffer
                if sectionItems.isEmpty { emptyMessage } else { graphicsHint }
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            .padding(10)
        }
        .safeAreaInset(edge: .bottom, spacing: 0) { modeBar }
        .toolbar {
            ToolbarItem(placement: .principal) {
                Picker("Section", selection: Binding(get: { section }, set: { savedSection = $0.rawValue })) {
                    ForEach(LauncherSection.allCases, id: \.self) { Text(verbatim: $0.title).tag($0) }
                }
                .pickerStyle(.segmented).labelsHidden()
            }
            ToolbarItem(placement: .primaryAction) { libraryMenu }
        }
        .alert("Make FSR4Mac your default MFXSwitch provider?", isPresented: Binding(get: { overrides.pending != nil }, set: { if !$0 { overrides.pending = nil } }), presenting: overrides.pending) { path in
            Button("Make Default") { overrides.makeDefault(replacing: path) }
            Button("Cancel", role: .cancel) {}
        } message: { path in
            Text("Replace the current default (\(path)) for compatible apps? The previous provider will stay installed.")
        }
        .sheet(item: $launchGuide) { game in
            setupSheet(.notProton(game), launching: game)
        }
        .sheet(item: $setup) { item in
            if case .mac(let game) = item, game.signing.unsupported {
                SigningHelp(game: game)
            } else if case .mac(let game) = item, let id = game.steamID, library.launch.ready {
                SteamSetup(game: game, steamID: id, library: library)
            } else {
                setupSheet(item)
            }
        }
        .onChange(of: library.scanning) { if !plugin.busy { plugin.refresh() } }
        .onReceive(DistributedNotificationCenter.default().publisher(for: Notification.Name("org.fsr4mac.settingsChanged"))) { _ in
            library.mode = .saved()
        }
        .onReceive(NotificationCenter.default.publisher(for: NSApplication.didBecomeActiveNotification)) { _ in
            library.mode = .saved()
            if !plugin.busy { plugin.refresh() }
        }
        .task { plugin.refresh(); library.refresh(); model.refresh(); await library.probeModes() }
    }

    // MARK: Sections

    private var items: [LibraryItem] {
        LibraryItem.sorted(games: library.visible, steam: library.visibleNotProtonGames, bottles: model.bottles)
    }

    private var section: LauncherSection { .initial(saved: savedSection, items: items) }
    private var sectionItems: [LibraryItem] { items.filter { $0.section == section } }
    private var busy: Bool { model.busy || plugin.busy || library.scanning }

    /// Things that need attention. Nothing is shown when all is well.
    @ViewBuilder private var notices: some View {
        updateNotice
        if library.mode.profile != nil && !Chip.hasNeuralAccelerators {
            notice(Text("FSR 4 may run slowly on this Mac without GPU tensor acceleration. Try “Use system default” for better performance."), warning: true)
        }
        if let banner = model.banner { BannerView(banner: banner) { model.banner = nil } }
        if let message = library.notice { notice(Text(message)) }
        if let error = plugin.error ?? overrides.failure { notice(Text(error), warning: true) }
        if overrides.conflict {
            notice(Text("Another entry uses the FSR4Mac provider ID. Check the registration in Finder."), warning: true)
            Button("Show in Finder") { overrides.reveal() }.padding(.leading, 10)
        } else if overrides.current == .blocked {
            notice(Text("The default path is occupied by a file or folder. It will be left alone."), warning: true)
        }
    }

    @ViewBuilder private var updateNotice: some View {
        switch updater.state {
        case .idle: EmptyView()
        case .checking: notice(Text("Checking for updates…"))
        case .upToDate: notice(Text("You have the latest version of FSR4Mac."))
        case .available(let release):
            updateRow(release) {
                // A running game loads its files from this app.
                if activity.hosts.isEmpty { Link("What’s new", destination: release.notes).foregroundStyle(Color.accentColor) }
                else { Text("Quit the game to update") }
            } actions: {
                Button("Update") { Task { await updater.install(release) } }
                    .buttonStyle(.borderedProminent)
                    .disabled(busy || !activity.hosts.isEmpty)
            }
        case .downloading(let release, let fraction):
            updateRow(release) {
                if fraction < 1 { Text("Downloading…") } else { Text("Installing…") }
            } actions: {
                ProgressView(value: fraction).frame(width: 90)
            }
        case .failed(let error):
            notice(Text(error.localizedDescription), warning: true)
            HStack {
                Button("Try Again") { Task { await updater.check(quietly: false) } }
                Link("Download", destination: AppUpdater.downloads).buttonStyle(.bordered)
                if error == .denied { Button("Open App Management") { openAppManagement() } }
            }
            .controlSize(.small).padding(.leading, 32)
        }
    }

    private func updateRow<Detail: View, Actions: View>(_ release: AppRelease, @ViewBuilder detail: () -> Detail,
                                                       @ViewBuilder actions: () -> Actions) -> some View {
        LauncherRow(title: "FSR4Mac \(release.version)") {
            Image(nsImage: NSApp.applicationIconImage).resizable()
        } detail: { detail() } actions: { actions() }
    }

    private func notice(_ message: Text, warning: Bool = false) -> some View {
        HStack(alignment: .firstTextBaseline, spacing: 8) {
            if warning { Image(systemName: "exclamationmark.triangle.fill").foregroundStyle(.orange) }
            message.font(.callout).fixedSize(horizontal: false, vertical: true).textSelection(.enabled)
        }
        .padding(.horizontal, 10).padding(.vertical, 6)
    }

    private var libraryMenu: some View {
        Menu {
            Button("Add Game…") { library.choose() }
            Button("Add Game Folder…") { library.chooseFolder() }
            if !library.folders.isEmpty {
                Menu("Stop Scanning Folder") {
                    ForEach(library.folders, id: \.self) { path in
                        Button(path) { library.forgetFolder(path) }
                    }
                }
            }
            Divider()
            Button("Choose bottle folder…") {
                if let bottle = model.chooseBottle() { openSetup(.bottle(bottle)) }
            }
            Button("Choose CrossOver…") { model.chooseCrossOver() }
            Divider()
            Picker("Filter", selection: Bindable(library).showAll) {
                Text("Supported Games").tag(false)
                Text("All").tag(true)
            }
            .pickerStyle(.inline).labelsHidden()
            Button("Refresh List") { library.refresh(); model.refresh(); plugin.refresh() }
        } label: { Label("Add", systemImage: "plus") }
        .menuIndicator(.hidden)
        .disabled(busy)
    }

    /// What this tab cannot work without, each with one button.
    @ViewBuilder private var setupRows: some View {
        switch section {
        case .steam:
            if !plugin.steamInstalled {
                setupRow("Steam", detail: Text("Library for Mac and Windows games")) {
                    Link("Download", destination: URL(string: "https://store.steampowered.com/about/")!)
                }
            }
            if plugin.supported && plugin.state != .installed {
                setupRow(String(localized: "FSR 4 plugin"), detail: pluginDetail) {
                    if plugin.busy { ProgressView().controlSize(.small) }
                    Button(plugin.state == .repair ? "Update Plugin" : "Install") { plugin.change() }
                        .buttonStyle(.borderedProminent)
                        .disabled(busy || !library.launch.ready || plugin.state == .conflict)
                }
            }
        case .crossover where model.crossover == nil && !model.checking:
            setupRow("CrossOver", detail: Text("Runs Windows games without Steam")) {
                Button("Choose…") { model.chooseCrossOver() }
                Link("Download", destination: SystemCheck.crossoverSite)
            }
        case .mac, .crossover:
            EmptyView()
        }
    }

    // Mac games in Steam work without NotProton, so it comes after them.
    @ViewBuilder private var notProtonOffer: some View {
        if section == .steam && !plugin.supported {
            setupRow("NotProton", detail: Text("Runs Windows games from Steam")) {
                Link("Download", destination: NotProtonSection.downloads)
            }
        }
    }

    private var pluginDetail: Text {
        switch plugin.state {
        case .conflict: Text("Existing plugin files are unmanaged. No files were changed.")
        case .repair: Text("FSR 4 plugin needs an update")
        case .absent, .installed: Text("Adds FSR 4 to NotProton games")
        }
    }

    private func setupRow<Actions: View>(_ title: String, detail: Text, @ViewBuilder actions: () -> Actions) -> some View {
        LauncherRow(title: title) {
            RowTile { Image(systemName: "arrow.down").font(.system(size: 14, weight: .semibold)) }
        } detail: { detail } actions: {
            actions().buttonStyle(.bordered)
        }
    }

    @ViewBuilder private var emptyMessage: some View {
        if library.scanning || model.checking {
            ProgressView().controlSize(.small).frame(maxWidth: .infinity).padding(.top, 60)
        } else {
            switch section {
            case .steam where plugin.steamInstalled:
                message(Text("No supported games in Steam. Choose All in the + menu to see the rest."))
            case .mac:
                VStack(spacing: 12) {
                    message(Text("No Mac games with MetalFX found."))
                    Button("Add Game…") { library.choose() }
                }
            case .crossover where model.crossover != nil:
                message(Text("No bottles yet. Create one in CrossOver."))
            case .steam, .crossover:
                EmptyView()
            }
        }
    }

    private func message(_ text: Text) -> some View {
        text.foregroundStyle(.secondary).multilineTextAlignment(.center)
            .frame(maxWidth: .infinity).padding(.horizontal, 40).padding(.top, 60)
    }

    // Upscaling starts only after this choice, so the reminder stays next to the games.
    private var graphicsHint: some View {
        Group {
            switch section {
            case .steam: Text("In the game’s graphics settings, select **MetalFX Temporal** (Mac) or **DLSS Super Resolution** (Windows).")
            case .mac: Text("In the game’s graphics settings, select **MetalFX Temporal**.")
            case .crossover: Text("In the game’s graphics settings, select **DLSS Super Resolution**.")
            }
        }
        .font(.caption).foregroundStyle(.secondary)
        .fixedSize(horizontal: false, vertical: true)
        .padding(.horizontal, 10).padding(.top, 8)
    }

    // MARK: Modes

    private var modeBar: some View {
        HStack(spacing: 0) {
            UpscalerPicker(library: library) { mode in
                overrides.perform {
                    try overrides.provider.setMode(mode)
                    library.mode = mode
                    library.notice = nil
                }
            }
            .disabled(model.busy || plugin.busy)
            Divider().frame(height: 26)
            FrameGenerationPicker(overrides: overrides, showSetup: $showANRSetup, busy: model.busy || plugin.busy)
        }
        .glassEffect(.regular, in: .rect(cornerRadius: 16))
        .padding(10)
    }

    // MARK: Rows

    private func libraryRow(_ item: LibraryItem) -> some View {
        LauncherRow(title: item.name) { itemIcon(item) } detail: { itemDetail(item) } actions: {
            primaryAction(item).disabled(busy)
        }
        .help(item.id)
        .accessibilityElement(children: .contain)
        .contextMenu {
            if case .mac(let game) = item, game.steamID != nil, !game.signing.unsupported, library.launch.ready {
                Button("Steam Launch Options…") { openSetup(item) }.disabled(busy)
            } else if case .notProton = item {
                Button("Steam Compatibility Settings…") { openSetup(item) }.disabled(busy)
            }
        }
    }

    @ViewBuilder private func itemIcon(_ item: LibraryItem) -> some View {
        switch item {
        case .mac(let game):
            Image(nsImage: NSWorkspace.shared.icon(forFile: game.id)).resizable()
        case .notProton(let game):
            RowTile { Text(verbatim: String(game.name.prefix(1)).uppercased()).font(.system(size: 16, weight: .semibold)) }
        case .bottle:
            if let app = model.crossover {
                Image(nsImage: NSWorkspace.shared.icon(forFile: app.path)).resizable()
            } else {
                RowTile { Image(systemName: "shippingbox") }
            }
        }
    }

    private func warningField(_ title: LocalizedStringKey) -> some View {
        HStack(spacing: 3) {
            Image(systemName: "exclamationmark.triangle.fill").foregroundStyle(.yellow)
            Text(title).foregroundStyle(colorScheme == .dark ? Color.yellow : Color(red: 0.49, green: 0.36, blue: 0))
        }
    }

    @ViewBuilder private func itemDetail(_ item: LibraryItem) -> some View {
        switch item {
        case .mac(let game):
            switch game.signing {
            case .blocked(let hardened, _): warningField(hardened ? "Hardened Runtime" : "Library Validation")
            case .unknown: Text("Signing unknown")
            case .ordinary, .hardenedWithExceptions:
                if !game.temporal { Text("MetalFX Temporal unconfirmed") }
                else if game.steamID != nil { Text("Mac") }
                else { Text("MetalFX Temporal detected") }
            }
        case .notProton(let game):
            if game.dlssDetected { Text("Windows · NotProton") }
            else { warningField("No upscaler detected") }
        case .bottle(let bottle):
            if !bottle.installed { Text("FSR 4 not installed") }
            else if !model.ownsInstall(bottle) { warningField("Installed from another folder") }
            else if model.outdated.contains(bottle.id) { warningField("FSR 4 needs an update") }
            else { Text("FSR 4 installed") }
        }
    }

    @ViewBuilder
    private func primaryAction(_ item: LibraryItem) -> some View {
        switch item.action(runtimeReady: library.launch.ready, supportsPlugins: plugin.supported,
                           plugin: plugin.state, steamConfirmed: library.confirmedGames.contains(item.id)) {
        case .setup:
            Button(needsUpdate(item) ? "Update" : "Setup") {
                if case .notProton(let game) = item, plugin.supported, plugin.state == .installed {
                    plugin.error = nil
                    launchGuide = game
                } else { openSetup(item) }
            }.buttonStyle(.bordered)
            // CrossOver starts the games of a bottle, so offer the way there.
            if case .bottle(let bottle) = item, bottle.installed, let app = model.crossover {
                Button("Open") { NSWorkspace.shared.open(app) }.buttonStyle(.borderedProminent)
            }
        case .install:
            Button("Install") { openSetup(item) }.buttonStyle(.borderedProminent)
        case .launch:
            Button("Launch") { launch(item) }.buttonStyle(.borderedProminent)
        }
    }

    private func needsUpdate(_ item: LibraryItem) -> Bool {
        guard case .bottle(let bottle) = item else { return false }
        return model.outdated.contains(bottle.id)
    }

    private func launch(_ item: LibraryItem) {
        switch item {
        case .mac(let game):
            if game.steamID != nil { library.playInSteam(game) }
            else { library.play(game) }
        case .notProton(let game):
            if !plugin.play(game) && (!plugin.supported || plugin.state != .installed) {
                openSetup(item)
            }
        case .bottle: break
        }
    }

    private func openSetup(_ item: LibraryItem) {
        if case .bottle(let bottle) = item {
            model.selectedID = bottle.id
            model.syncOptions()
        }
        plugin.error = nil
        setup = item
    }

    private func setupHeight(_ item: LibraryItem) -> CGFloat {
        switch item {
        case .mac: 310
        case .bottle: 520
        case .notProton(let game):
            (plugin.supported && plugin.state == .installed ? 310 : 450) + (game.dlssDetected ? 0 : 96)
        }
    }

    private func setupSheet(_ item: LibraryItem, launching: NotProtonGame? = nil) -> some View {
        VStack(spacing: 0) {
            HStack {
                Text(item.name).font(.title2.bold()).lineLimit(1)
                Spacer()
                if let launching {
                    SteamDetailsButton(steamID: launching.id) { plugin.error = String(localized: "Could not open Steam.") }
                }
            }.padding()
            Divider()
            Form {
                switch item {
                case .mac:
                    Text("The native runtime is missing. Rebuild the app with the native package.")
                case .notProton(let game):
                    NotProtonSection(plugin: plugin, game: game)
                case .bottle(let bottle):
                    if model.selected?.id == bottle.id {
                        if let banner = model.banner { BannerView(banner: banner) { model.banner = nil } }
                        if !model.requirements.isEmpty && !model.requirementsMet { requirementsSection }
                        Section {
                            Text(status(of: bottle)).fixedSize(horizontal: false, vertical: true)
                            if let detail = model.frameworkDetail {
                                Text(detail).font(.caption).foregroundStyle(.secondary).textSelection(.enabled)
                            }
                            if model.hasMultipleApps {
                                Button("Choose CrossOver…") { model.chooseCrossOver() }.disabled(model.busy)
                            }
                            bottleOptions
                            actionRow
                            bottleTools
                        }
                        logSection
                    } else {
                        Text("Pick a bottle.")
                    }
                }
            }
            .formStyle(.grouped)
            HStack {
                Spacer()
                if let launching, plugin.state == .installed && plugin.supported {
                    Button("Cancel", role: .cancel) { launchGuide = nil }.keyboardShortcut(.cancelAction)
                    Button("Launch") {
                        if plugin.play(launching) { launchGuide = nil }
                    }
                    .keyboardShortcut(.defaultAction)
                } else {
                    Button("Done") { setup = nil; launchGuide = nil }.keyboardShortcut(.cancelAction)
                        .disabled(model.busy || plugin.busy)
                }
            }.padding()
        }
        .frame(width: 440, height: setupHeight(item))
        .interactiveDismissDisabled(model.busy || plugin.busy)
        .alert("A CrossOver bottle is running", isPresented: Binding(get: { confirmRunning != nil }, set: { if !$0 { confirmRunning = nil } }), presenting: confirmRunning) { bottle in
            Button("Install Anyway") {
                if model.selectedID == bottle.id { model.install() }
            }
            Button("Cancel", role: .cancel) {}
        } message: { _ in
            Text("Quit the game and close its bottle first: a bottle reads its settings only when it starts.")
        }
        .alert(item: $confirmRemove) { bottle in
            Alert(title: Text("Remove FSR 4 from “\(bottle.name)”?"),
                  message: Text("The bottle goes back to CrossOver's own D3DMetal. Games and saves are not touched."),
                  primaryButton: .destructive(Text("Remove")) { model.restore(bottle) },
                  secondaryButton: .cancel())
        }
    }

    // MARK: Requirements

    private var requirementsSection: some View {
        Section {
            ForEach(model.requirements.filter { !$0.ok }) { requirement in
                HStack(alignment: .firstTextBaseline, spacing: 10) {
                    StatusIcon(ok: requirement.ok)
                    VStack(alignment: .leading, spacing: 2) {
                        Text(requirement.title)
                        Text(requirement.detail)
                            .font(.caption)
                            .foregroundStyle(.secondary)
                            .textSelection(.enabled)
                    }
                    Spacer()
                    if let fix = requirement.secondaryFix, let title = requirement.secondaryFixTitle {
                        Button(title) { model.fix(fix, for: requirement) }
                            .disabled(model.busy)
                    }
                    if let fix = requirement.fix, let title = requirement.fixTitle {
                        Button(title) { model.fix(fix, for: requirement) }
                            .disabled(model.busy)
                    }
                }
                .accessibilityElement(children: .combine)
            }
        } header: {
            Text("Bottle installation")
        }
    }

    // MARK: Bottles

    private func status(of bottle: Bottle) -> String {
        guard bottle.installed else { return String(localized: "FSR 4 not installed") }
        guard model.ownsInstall(bottle) else {
            return String(localized: "Installed from another folder (\(bottle.root ?? "?")). Reinstall to switch to this app.")
        }
        if bottle.globalMode { return String(localized: "Installed · Global mode") }
        switch bottle.profile {
        case "exact-fast": return String(localized: "Installed · FSR 4.1.1 Full")
        case "exact": return String(localized: "Installed · FSR 4.1.2 Exact (bit-exact)")
        case "fsr4": return String(localized: "Installed · FSR 4")
        case "lossy2": return String(localized: "Installed · FSR 4.1.2 Lossy")
        case "int8-lite": return String(localized: "Installed · FSR 4.1.2 Lite")
        default: return String(localized: "Installed · Previous FSR model")
        }
    }

    // MARK: Options and actions

    private var bottleOptions: some View {
        VStack(alignment: .leading, spacing: 4) {
            Toggle("Show the FSR 4 panel next to the game", isOn: $model.panel)
                .disabled(model.busy)
            if model.panel {
                Text("Switch modes and sharpness while playing, no restart needed.")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
        }
    }

    @ViewBuilder
    private var actionRow: some View {
        if let activity = model.activity {
            HStack(spacing: 10) {
                ProgressView().controlSize(.small)
                VStack(alignment: .leading, spacing: 2) {
                    Text(activity).bold()
                    if !model.step.isEmpty {
                        Text(model.step).font(.caption).foregroundStyle(.secondary)
                    }
                }
                Spacer()
            }
            .accessibilityElement(children: .combine)
        } else {
            HStack {
                if let hint = installHint {
                    Text(hint).font(.caption).foregroundStyle(.secondary)
                }
                Spacer()
                if let bottle = model.selected, bottle.installed {
                    Button("Remove…", role: .destructive) { confirmRemove = bottle }
                }
                Button(installTitle) { startInstall() }
                    .buttonStyle(.borderedProminent)
                    .keyboardShortcut(.defaultAction)
                    .disabled(!model.canInstall)
            }
        }
    }

    private var installTitle: String {
        guard let bottle = model.selected else { return String(localized: "Install") }
        return bottle.installed
            ? String(localized: "Reinstall in “\(bottle.name)”")
            : String(localized: "Install in “\(bottle.name)”")
    }

    private var installHint: String? {
        if model.payload == nil { return String(localized: "This build has no FSR files. Build it with tools/installer/build_app.py.") }
        if model.selected == nil { return String(localized: "Pick a bottle.") }
        return nil
    }

    private func startInstall() {
        guard case .bottle(let bottle) = setup else { return }
        Task {
            let running = await model.bottleRunning()
            guard setup?.id == LibraryItem.bottle(bottle).id, model.selectedID == bottle.id else { return }
            if running {
                confirmRunning = bottle
            } else {
                model.install()
            }
        }
    }

    // MARK: Log

    private var logSection: some View {
        Section {
            DisclosureGroup("Log", isExpanded: $model.showLog) {
                ScrollViewReader { proxy in
                    ScrollView {
                        Text(model.log.isEmpty ? String(localized: "Nothing yet.") : model.log)
                            .font(.system(.caption, design: .monospaced))
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .textSelection(.enabled)
                            .padding(6)
                        Color.clear.frame(height: 1).id("end")
                    }
                    .frame(minHeight: 140, maxHeight: 260)
                    .background(.background.secondary, in: RoundedRectangle(cornerRadius: 6))
                    .onChange(of: model.log) { proxy.scrollTo("end", anchor: .bottom) }
                    .onAppear { proxy.scrollTo("end", anchor: .bottom) }
                }
                HStack {
                    Spacer()
                    Button("Copy Log") { model.copyLog() }
                        .disabled(model.log.isEmpty)
                }
            }
        }
    }

    private var bottleTools: some View {
        HStack(spacing: 12) {
            Button("Open FSR 4 Panel") { model.openPanel() }
                .disabled(!FileManager.default.fileExists(atPath: model.panelApp.path))
            Button("Game Log") { model.openLog() }
                .disabled(!FileManager.default.fileExists(atPath: model.logURL.path))
            Button("Show Files") { model.revealFolder() }
                .disabled(!FileManager.default.fileExists(atPath: model.root.path))
        }
        .controlSize(.small)
    }
}

private struct StatusIcon: View {
    let ok: Bool

    var body: some View {
        Image(systemName: ok ? "checkmark.circle.fill" : "exclamationmark.triangle.fill")
            .foregroundStyle(ok ? .green : .orange)
            .accessibilityLabel(ok ? Text("Ready") : Text("Needs attention"))
    }
}

@MainActor private func openAppManagement() {
    NSWorkspace.shared.open(URL(string: "x-apple.systempreferences:com.apple.preference.security?Privacy_AppBundles")!)
}

private struct BannerView: View {
    let banner: Banner
    let dismiss: () -> Void

    var body: some View {
        HStack(alignment: .top, spacing: 10) {
            Image(systemName: icon)
                .foregroundStyle(color)
                .font(.title3)
                .accessibilityHidden(true)
            VStack(alignment: .leading, spacing: 3) {
                Text(banner.title).bold()
                Text(banner.message)
                    .font(.callout)
                    .foregroundStyle(.secondary)
                    .textSelection(.enabled)
                    .fixedSize(horizontal: false, vertical: true)
                if banner.showAppManagement {
                    Button("Open App Management") { openAppManagement() }
                    .padding(.top, 5)
                }
            }
            Spacer()
            Button(action: dismiss) {
                Image(systemName: "xmark")
            }
            .buttonStyle(.borderless)
            .accessibilityLabel(Text("Dismiss"))
        }
        .padding(10)
        .background(color.opacity(0.12), in: RoundedRectangle(cornerRadius: 8))
        .accessibilityElement(children: .contain)
    }

    private var icon: String {
        switch banner.style {
        case .success: "checkmark.circle.fill"
        case .failure: "xmark.octagon.fill"
        case .info: "info.circle.fill"
        }
    }

    private var color: Color {
        switch banner.style {
        case .success: .green
        case .failure: .red
        case .info: .blue
        }
    }
}

/// A game that is running with FSR 4 right now.
private struct ActivityRow: View {
    let host: HookActivity
    let titles: [String: String]

    var body: some View {
        HStack(alignment: .firstTextBaseline, spacing: 10) {
            Group {
                switch host.indicator {
                case .active: Circle().fill(Color.green)
                case .recent: Circle().strokeBorder(Color.green, lineWidth: 1.5)
                case .loaded: Circle().fill(Color.yellow)
                }
            }
            .frame(width: 9, height: 9)
            .accessibilityHidden(true)
            VStack(alignment: .leading, spacing: 2) {
                Text(verbatim: host.displayName(titles: titles))
                    .fontWeight(.medium).lineLimit(1).help(host.name)
                Group {
                    if host.secondsSinceFrame != nil || host.frameGeneration == nil {
                        Text(verbatim: host.message)
                    }
                    if let generation = host.frameGeneration {
                        Text(verbatim: generation.message)
                    }
                }
                .font(.caption).monospacedDigit().foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
            }
        }
        .padding(.horizontal, 10).padding(.vertical, 8)
        .accessibilityElement(children: .combine)
    }
}

/// One line of the launcher: icon, name, a short note and its buttons.
private struct LauncherRow<Icon: View, Detail: View, Actions: View>: View {
    let title: String
    @ViewBuilder let icon: Icon
    @ViewBuilder let detail: Detail
    @ViewBuilder let actions: Actions
    @State private var hovered = false

    var body: some View {
        HStack(spacing: 12) {
            icon.frame(width: 36, height: 36).accessibilityHidden(true)
            VStack(alignment: .leading, spacing: 2) {
                Text(verbatim: title).fontWeight(.medium)
                detail.font(.caption).foregroundStyle(.secondary)
            }
            .lineLimit(1)
            Spacer(minLength: 8)
            HStack(spacing: 6) { actions }.buttonBorderShape(.capsule).fixedSize()
        }
        .padding(.horizontal, 10).frame(minHeight: 54)
        .background(.primary.opacity(hovered ? 0.05 : 0), in: .rect(cornerRadius: 14))
        .contentShape(.rect)
        .onHover { hovered = $0 }
    }
}

/// Stands in for an icon where the game or tool has none on this Mac.
private struct RowTile<Content: View>: View {
    @ViewBuilder let content: Content

    var body: some View {
        content.foregroundStyle(.secondary)
            .frame(width: 32, height: 32)
            .background(.quaternary, in: .rect(cornerRadius: 9))
    }
}

/// Half of the bottom bar: a caption and the current choice.
struct ModeButton: View {
    let caption: Text
    let value: Text
    var opensMenu = true
    let action: () -> Void

    var body: some View {
        Button(action: action) {
            HStack(spacing: 8) {
                VStack(alignment: .leading, spacing: 1) {
                    caption.font(.caption).foregroundStyle(.secondary)
                    value.fontWeight(.medium)
                }
                .lineLimit(1)
                Spacer(minLength: 0)
                if opensMenu {
                    Image(systemName: "chevron.up.chevron.down").font(.caption2.bold()).foregroundStyle(.secondary)
                }
            }
            .padding(.horizontal, 14).frame(maxWidth: .infinity, minHeight: 50)
            .contentShape(.rect)
        }
        .buttonStyle(.plain)
        .accessibilityLabel(caption)
        .accessibilityValue(value)
    }
}

private struct SteamDetailsButton: View {
    let steamID: String
    let onFailure: () -> Void

    var body: some View {
        Button {
            guard let id = UInt32(steamID), id > 0,
                  let url = URL(string: "steam://nav/games/details/\(id)"),
                  NSWorkspace.shared.open(url) else { onFailure(); return }
        } label: {
            Label("Open in Steam", systemImage: "arrow.up.right.square")
        }
    }
}

private struct SteamSetup: View {
    let game: NativeGame
    let steamID: String
    let library: NativeLibrary
    @Environment(\.dismiss) private var dismiss
    @State private var copied = false
    @State private var failed = false

    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            HStack(spacing: 12) {
                Image(nsImage: NSWorkspace.shared.icon(forFile: game.id))
                    .resizable().frame(width: 44, height: 44).accessibilityHidden(true)
                VStack(alignment: .leading, spacing: 3) {
                    Text(game.name).font(.title2.bold()).lineLimit(1)
                    Text("Launch through Steam").foregroundStyle(.secondary)
                }
                Spacer()
                SteamDetailsButton(steamID: steamID) { failed = true }
            }
            Text("In your Steam library, right-click the game and choose **Properties → General**. Save any existing launch options, then paste this command into **Launch Options**.")
            VStack(alignment: .leading, spacing: 10) {
                Text(verbatim: library.launch.steamOptions)
                    .font(.system(.callout, design: .monospaced)).textSelection(.enabled)
                    .frame(maxWidth: .infinity, alignment: .leading)
                Button {
                    copied = library.copySteamOption()
                } label: {
                    if copied { Label("Copied", systemImage: "checkmark") }
                    else { Label("Copy Launch Option", systemImage: "doc.on.doc") }
                }
                .task(id: copied) {
                    guard copied else { return }
                    try? await Task.sleep(for: .seconds(2))
                    copied = false
                }
            }
            .padding(12).background(.quaternary, in: RoundedRectangle(cornerRadius: 10))
            Text("Close Properties, then launch the game and select **MetalFX Temporal** in its graphics settings. You can use **Play** in Steam from now on.")
            if failed { Text("Could not open Steam.").foregroundStyle(.red) }
            Divider()
            HStack {
                Spacer()
                Button("Cancel", role: .cancel) { dismiss() }.keyboardShortcut(.cancelAction)
                Button("Launch") {
                    guard library.playInSteam(game) else { failed = true; return }
                    dismiss()
                }
                .keyboardShortcut(.defaultAction)
            }
        }
        .padding(20).frame(width: 440).fixedSize(horizontal: false, vertical: true)
    }
}

private struct SigningHelp: View {
    let game: NativeGame
    @Environment(\.dismiss) private var dismiss
    @State private var copied = false

    private var instructions: String {
        guard case let .blocked(_, missing) = game.signing else { return "" }
        let keys = missing.joined(separator: "\n")
        return [
            String(localized: "Check the installed game for FSR 4 compatibility. Leave the original app untouched."),
            game.executable.path,
            String(localized: "1. Check whether you have permission to modify a local test copy. Inspect the app’s signature and entitlements. FSR4Mac found these missing exceptions:"),
            keys,
            String(localized: "2. A separate test copy may be possible without source code. If the game requires the publisher’s signature or restricted entitlements you cannot retain, request a compatible build from the publisher."),
            String(localized: "3. If authorized, prepare a separately signed test copy. Keep Hardened Runtime enabled and limit any exceptions to those listed above. These exceptions allow external code to load."),
            String(localized: "4. Verify the copy’s signature and entitlements. Choose + → Add Game… in FSR4Mac, select the copy, then launch it. Enable MetalFX Temporal in the game and check the log for an FSR 4 frame.")
        ].joined(separator: "\n\n")
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            HStack(spacing: 12) {
                Image(nsImage: NSWorkspace.shared.icon(forFile: game.id))
                    .resizable().frame(width: 48, height: 48).accessibilityHidden(true)
                VStack(alignment: .leading, spacing: 4) {
                    Text(game.name).font(.title2.bold()).lineLimit(1)
                    if case .blocked(let hardened, _) = game.signing {
                        HStack(spacing: 5) {
                            Image(systemName: "exclamationmark.triangle.fill").foregroundStyle(.yellow)
                            Text(hardened ? "Hardened Runtime" : "Library Validation")
                                .foregroundStyle(.secondary)
                        }
                    }
                }
            }
            Text("This game’s signing settings prevent FSR 4 from loading. A developer or coding agent can try to follow the instructions below to create a compatible build.")
                .fixedSize(horizontal: false, vertical: true)
            VStack(spacing: 0) {
                HStack {
                    Image(systemName: "chevron.left.forwardslash.chevron.right").foregroundStyle(.secondary)
                    Text("Developer instructions").font(.headline)
                    Spacer()
                    Button {
                        NSPasteboard.general.clearContents()
                        copied = NSPasteboard.general.setString(instructions, forType: .string)
                    } label: {
                        if copied { Label("Copied", systemImage: "checkmark") }
                        else { Label("Copy instructions", systemImage: "doc.on.doc") }
                    }
                    .controlSize(.small)
                    .task(id: copied) {
                        guard copied else { return }
                        try? await Task.sleep(for: .seconds(2))
                        copied = false
                    }
                }
                .padding(.horizontal, 14).padding(.vertical, 10)
                Divider()
                ScrollView {
                    Text(verbatim: instructions)
                        .font(.system(size: 12, design: .monospaced))
                        .lineSpacing(3).textSelection(.enabled)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .padding(14)
                }
                .background(.background)
            }
            .background(.quaternary.opacity(0.4))
            .clipShape(RoundedRectangle(cornerRadius: 10))
            .overlay(RoundedRectangle(cornerRadius: 10).strokeBorder(.separator))
            HStack {
                Spacer()
                Button("Done") { dismiss() }.keyboardShortcut(.defaultAction)
            }
        }
        .onExitCommand { dismiss() }
        .padding(20)
        .frame(width: 440, height: 520)
    }
}

private struct UpscalerPicker: View {
    let library: NativeLibrary
    let select: (NativeMode) -> Void
    @State private var expanded = false
    @State private var highlighted: NativeMode?
    @FocusState private var keyboardActive: Bool

    private let groups: [[NativeMode]] = [[.lite, .full, .system], [.liteRG, .fullRG], [.v3, .v4, .bbr]]

    private var caption: Text {
        if available(library.mode) { return Text("Upscaler") }
        return Text(library.probing ? "Checking GPU…" : "Unavailable · Using system MetalFX")
    }

    private func available(_ mode: NativeMode) -> Bool {
        mode.profile != nil || mode == .system || library.variants.contains(mode)
    }

    private func title(_ mode: NativeMode) -> Text {
        if mode == .system { return Text("Use system default") }
        return Text(verbatim: mode.name)
    }

    private func detail(_ mode: NativeMode) -> Text {
        switch mode {
        case .full: Text("Full neural model")
        case .lite: Text("Compact neural model")
        case .fullRG: Text("Full model on a smaller grid")
        case .liteRG: Text("Compact model on a smaller grid")
        case .system:
            if let system = library.systemVariant {
                Text(verbatim: system.name)
            } else {
                Text("Let macOS choose the upscaler")
            }
        case .v3, .v4, .bbr:
            if mode == library.systemVariant { Text("Current system default") }
            else if mode == .bbr { Text("Neural reconstruction") }
            else { Text("Temporal reconstruction · \(mode.rawValue)") }
        }
    }

    private func tierName(_ tier: NativeMode.Tier) -> Text {
        switch tier {
        case .low: Text("Low")
        case .medium: Text("Medium")
        case .high: Text("High")
        }
    }

    private func badge(_ tier: NativeMode.Tier, label: Text) -> some View {
        tierName(tier)
            .font(.caption.weight(.medium))
            .foregroundStyle(tier == .high ? Color.accentColor : .primary)
            .frame(minWidth: 48)
            .padding(.horizontal, 6).padding(.vertical, 3)
            .background(tier == .high ? Color.accentColor.opacity(0.13) : Color.secondary.opacity(0.10),
                        in: Capsule())
            .frame(width: 88)
            .accessibilityLabel(label)
            .accessibilityValue(tierName(tier))
    }

    @ViewBuilder
    private func ratings(_ mode: NativeMode) -> some View {
        let reference = mode == .system ? library.systemVariant : mode
        if let performance = reference?.performance, let quality = reference?.quality,
           let time = reference?.milliseconds {
            HStack(spacing: 4) {
                badge(performance, label: Text("Performance"))
                badge(quality, label: Text("Quality"))
            }
            .help("M5 · 1080p · \(time, specifier: "%.3f") ms")
        }
    }

    var body: some View {
        ModeButton(caption: caption, value: title(library.mode)) { expanded.toggle() }
            .popover(isPresented: $expanded, arrowEdge: .top) { choices }
    }

    private var choices: some View {
        VStack(alignment: .leading, spacing: 2) {
            HStack(spacing: 4) {
                Text("Recommended Upscalers").padding(.leading, 30)
                Spacer()
                Text("Performance").frame(width: 88)
                Text("Quality").frame(width: 88)
            }
            .font(.caption.weight(.semibold)).foregroundStyle(.secondary)
            .padding(.trailing, 8).padding(.vertical, 4)
            ForEach(groups.indices, id: \.self) { index in
                if index > 0 {
                    Divider().padding(.vertical, 4)
                    Group {
                        if index == 1 { Text("Reduced Grid") }
                        else { Text("Experimental MetalFX") }
                    }
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(.secondary)
                    .padding(.leading, 30).padding(.bottom, 2)
                }
                ForEach(groups[index], id: \.self) { mode in
                    row(mode)
                }
            }
        }
        .padding(8)
        .frame(width: 408)
        .focusable()
        .focused($keyboardActive)
        .focusEffectDisabled()
        .onAppear {
            highlighted = nil
            keyboardActive = true
        }
        .onKeyPress(keys: [.return, .space]) { _ in
            choose(highlighted ?? library.mode)
            return .handled
        }
        .onExitCommand { expanded = false }
        .onMoveCommand { direction in
            guard direction == .up || direction == .down else { return }
            let modes = groups.flatMap { $0 }.filter(available)
            let index = modes.firstIndex(of: highlighted ?? library.mode) ?? (direction == .up ? 0 : -1)
            highlighted = modes[(index + (direction == .up ? -1 : 1) + modes.count) % modes.count]
        }
    }

    private func choose(_ mode: NativeMode) {
        guard available(mode) else { return }
        expanded = false
        if mode != library.mode { select(mode) }
    }

    private func row(_ mode: NativeMode) -> some View {
        let selected = library.mode == mode
        let enabled = available(mode)
        return Button { choose(mode) } label: {
            HStack(spacing: 8) {
                Image(systemName: "checkmark").font(.body.bold()).foregroundStyle(Color.accentColor)
                    .frame(width: 14).opacity(selected ? 1 : 0).accessibilityHidden(true)
                VStack(alignment: .leading, spacing: 2) {
                    HStack {
                        title(mode)
                        Spacer()
                        if mode.profile != nil && !Chip.hasNeuralAccelerators {
                            Image(systemName: "exclamationmark.triangle.fill").foregroundStyle(.orange)
                                .help("FSR 4 may run slowly on this Mac without GPU tensor acceleration. Try “Use system default” for better performance.")
                        }
                    }
                    .fontWeight(selected ? .semibold : .medium)
                    if enabled {
                        detail(mode).font(.caption).foregroundStyle(.secondary)
                    } else {
                        Text(library.probing ? "Checking GPU…" : "Unavailable").font(.caption)
                    }
                }
                if enabled { ratings(mode) }
            }
            .padding(.horizontal, 8).padding(.vertical, 5)
            .background(highlighted == mode ? Color.accentColor.opacity(0.14) : .clear,
                        in: RoundedRectangle(cornerRadius: 6))
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .focusable(false)
        .onContinuousHover { phase in
            switch phase {
            case .active:
                if enabled && highlighted != mode { highlighted = mode }
            case .ended:
                if highlighted == mode { highlighted = nil }
            }
        }
        .accessibilityAddTraits(selected ? .isSelected : [])
        .disabled(!enabled)
    }
}
