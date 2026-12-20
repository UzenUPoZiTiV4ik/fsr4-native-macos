import AppKit
import SwiftUI

struct ContentView: View {
    @Environment(\.colorScheme) private var colorScheme
    @Bindable var model: InstallerModel
    let activity: ActivityMonitor
    @Bindable var overrides: MFXSwitchController
    @Binding var showANRSetup: Bool
    let plugin: NotProtonController
    private var library: NativeLibrary { plugin.library }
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
        VStack(spacing: 0) {
            header
            if library.mode.profile != nil && !Chip.hasNeuralAccelerators {
                Label {
                    Text("FSR 4 may run slowly on this Mac without GPU tensor acceleration. Try “Use system default” for better performance.")
                        .font(.callout).fixedSize(horizontal: false, vertical: true)
                } icon: {
                    Image(systemName: "exclamationmark.triangle.fill").foregroundStyle(.orange)
                }
                .frame(maxWidth: .infinity, alignment: .leading)
                .padding(.horizontal, 20).padding(.vertical, 10)
                .background(Color.orange.opacity(0.1))
            }
            Divider()
            Form {
                HookActivitySection(activity: activity)
                librarySection
                if overrides.canMakeDefault {
                    Section("MFXSwitch") {
                        HStack(spacing: 12) {
                            Text("Make FSR4Mac your default MFXSwitch provider?")
                                .fixedSize(horizontal: false, vertical: true)
                            Spacer(minLength: 0)
                            Button("Make Default") { overrides.makeDefault() }
                                .buttonStyle(.borderedProminent)
                        }
                    }
                } else if overrides.conflict {
                    Section("MFXSwitch") {
                        Text("Another entry uses the FSR4Mac provider ID. Check the registration in Finder.")
                        Button("Show in Finder") { overrides.reveal() }
                    }
                } else if overrides.current == .blocked {
                    Text("The default path is occupied by a file or folder. It will be left alone.")
                }
                if let failure = overrides.failure { Text(failure).foregroundStyle(.red) }
                NotProtonSection(plugin: plugin)
            }
            .formStyle(.grouped)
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

    // MARK: Header

    private var header: some View {
        HStack(spacing: 14) {
            Image(nsImage: NSApp.applicationIconImage)
                .resizable()
                .frame(width: 56, height: 56)
                .accessibilityHidden(true)
            VStack(alignment: .leading, spacing: 3) {
                Text("FSR4Mac")
                    .font(.title2.bold())
                Text("AMD FSR 4 upscaling on Apple Silicon")
                    .foregroundStyle(.secondary)
                Text(chipLine)
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
            Spacer()
            VStack(alignment: .trailing, spacing: 6) {
                modePicker
                FrameGenerationPicker(overrides: overrides, showSetup: $showANRSetup, busy: model.busy || plugin.busy)
            }
        }
        .padding(.horizontal, 20)
        .padding(.vertical, 14)
    }

    private var modePicker: some View {
        UpscalerPicker(library: library) { mode in
            overrides.perform {
                try overrides.provider.setMode(mode)
                library.mode = mode
                library.notice = nil
            }
        }
        .disabled(model.busy || plugin.busy)
    }

    private var chipLine: String {
        let version = model.payload?.version ?? "—"
        let backend = Chip.hasNeuralAccelerators
            ? String(localized: "native INT8 on the neural accelerators")
            : String(localized: "half-matrix INT8 backend")
        return "\(version) · \(Chip.name) · \(backend)"
    }

    // MARK: Games and bottles

    private var items: [LibraryItem] {
        LibraryItem.sorted(games: library.visible, steam: library.visibleNotProtonGames, bottles: model.bottles)
    }

    private var librarySection: some View {
        Section {
            HStack {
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
                    if model.hasMultipleApps {
                        Button("Choose CrossOver…") { model.chooseCrossOver() }
                    }
                } label: { Label("Add", systemImage: "plus") }
                .menuIndicator(.hidden)
                .menuStyle(.borderlessButton)
                .fixedSize()
                Button { library.refresh(); model.refresh() } label: {
                    Label("Refresh List", systemImage: "arrow.clockwise")
                }
                if library.scanning || model.checking { ProgressView().controlSize(.small) }
                Spacer()
                Picker("Filter", selection: Bindable(library).showAll) {
                    Text("Supported Games").tag(false)
                    Text("All").tag(true)
                }
                .labelsHidden()
                .pickerStyle(.menu)
                .fixedSize()
            }
            .disabled(model.busy || library.scanning)
            if let banner = model.banner {
                BannerView(banner: banner) { model.banner = nil }
            }
            if let message = library.notice {
                Text(message).foregroundStyle(.secondary)
            }
            if items.isEmpty && !library.scanning && !model.checking {
                Text("No matches. Add a game or bottle, or show all candidates.")
                    .foregroundStyle(.secondary)
            }
            ForEach(items) { item in
                libraryRow(item)
                    .listRowInsets(EdgeInsets(top: 2, leading: 4, bottom: 2, trailing: 4))
            }
        } header: {
            VStack(alignment: .leading, spacing: 5) {
                Text("Games and bottles")
                Text("In the game’s graphics settings, select **MetalFX Temporal** for native Mac games or **DLSS Super Resolution** for Windows games. Your compatibility tool must translate DLSS to MetalFX.")
                    .font(.callout).fontWeight(.regular).foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
    }

    private func libraryRow(_ item: LibraryItem) -> some View {
        HStack(spacing: 12) {
            itemLabel(item)
                .help(item.id)
            primaryAction(item)
                .disabled(model.busy || library.scanning || plugin.busy)
        }
        .padding(.horizontal, 10).padding(.vertical, 8)
        .accessibilityElement(children: .contain)
        .contextMenu {
            if case .mac(let game) = item, game.steamID != nil, !game.signing.unsupported, library.launch.ready {
                Button("Steam Launch Options…") { openSetup(item) }
                    .disabled(model.busy || library.scanning || plugin.busy)
            } else if case .notProton = item {
                Button("Steam Compatibility Settings…") { openSetup(item) }
                    .disabled(model.busy || library.scanning || plugin.busy)
            }
        }
    }

    private var fieldSeparator: some View {
        Text(verbatim: "·").accessibilityHidden(true)
    }

    private func warningField(_ title: LocalizedStringKey) -> some View {
        HStack(spacing: 3) {
            Image(systemName: "exclamationmark.triangle.fill").foregroundStyle(.yellow)
            Text(title).foregroundStyle(colorScheme == .dark ? Color.yellow : Color(red: 0.49, green: 0.36, blue: 0))
        }
    }

    private func itemLabel(_ item: LibraryItem) -> some View {
        HStack(spacing: 12) {
            switch item {
            case .mac(let game):
                Image(nsImage: NSWorkspace.shared.icon(forFile: game.id))
                    .resizable().frame(width: 36, height: 36)
            case .notProton:
                Image(systemName: "gamecontroller.fill").font(.title2).frame(width: 36)
            case .bottle:
                Image(systemName: "shippingbox.fill").font(.title2).frame(width: 36)
            }
            VStack(alignment: .leading, spacing: 3) {
                Text(item.name).fontWeight(.medium).lineLimit(1)
                HStack(spacing: 6) {
                    switch item {
                    case .mac(let game):
                        Text(game.steamID == nil ? "Mac" : "Mac · Steam")
                        fieldSeparator
                        Text(game.temporal ? "MetalFX Temporal detected" : "MetalFX Temporal unconfirmed")
                        if game.signing.unsupported || game.signing == .unknown {
                            fieldSeparator
                            switch game.signing {
                            case .blocked(let hardened, _):
                                warningField(hardened ? "Hardened Runtime" : "Library Validation")
                            case .unknown: Text("Signing unknown")
                            case .ordinary, .hardenedWithExceptions: EmptyView()
                            }
                        }
                    case .notProton(let game):
                        Text("NotProton · Steam")
                        fieldSeparator
                        if game.dlssDetected { Text("DLSS detected") }
                        else { warningField("No upscaler detected") }
                    case .bottle(let bottle):
                        Text("CrossOver bottle")
                        fieldSeparator
                        Text(status(of: bottle))
                            .foregroundStyle(bottle.installed ? (model.ownsInstall(bottle) ? Color.green : .orange) : .secondary)
                    }
                }
                .font(.caption).foregroundStyle(.secondary)
            }
            Spacer()
        }
    }

    @ViewBuilder
    private func primaryAction(_ item: LibraryItem) -> some View {
        switch item.action(runtimeReady: library.launch.ready, supportsPlugins: plugin.supported,
                           plugin: plugin.state, steamConfirmed: library.confirmedGames.contains(item.id)) {
        case .setup:
            Button("Setup") {
                if case .notProton(let game) = item, plugin.supported, plugin.state == .installed {
                    plugin.error = nil
                    launchGuide = game
                } else { openSetup(item) }
            }.buttonStyle(.bordered)
        case .install:
            Button("Install") { openSetup(item) }.buttonStyle(.borderedProminent)
        case .launch:
            Button("Launch") {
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
            .buttonStyle(.borderedProminent)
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
        .frame(width: 560, height: setupHeight(item))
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
            Spacer()
            Link("Guide", destination: Self.guideURL)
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
                    Button("Open App Management") {
                        NSWorkspace.shared.open(URL(string: "x-apple.systempreferences:com.apple.preference.security?Privacy_AppBundles")!)
                    }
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

private struct HookActivitySection: View {
    let activity: ActivityMonitor

    var body: some View {
        Section {
            ForEach(activity.hosts) { host in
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
                    VStack(alignment: .leading, spacing: 3) {
                        Text(verbatim: host.displayName(titles: activity.titles))
                            .fontWeight(.medium).lineLimit(1).help(host.name)
                        Group {
                            if host.secondsSinceFrame != nil || host.frameGeneration == nil {
                                Text(verbatim: host.message)
                            }
                            if let fg = host.frameGeneration {
                                Text(verbatim: fg.message)
                            }
                        }
                        .font(.callout).monospacedDigit().foregroundStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                    }
                }
                .accessibilityElement(children: .combine)
            }
        }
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
        .padding(24).frame(width: 540).fixedSize(horizontal: false, vertical: true)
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
            String(localized: "4. Verify the copy’s signature and entitlements. Choose Add → Add Game… in FSR4Mac, select the copy, then launch it. Enable MetalFX Temporal in the game and check the log for an FSR 4 frame.")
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
        .padding(22)
        .frame(width: 590, height: 540)
    }
}

private struct UpscalerPicker: View {
    let library: NativeLibrary
    let select: (NativeMode) -> Void
    @State private var expanded = false
    @State private var highlighted: NativeMode?
    @FocusState private var keyboardActive: Bool

    private let groups: [[NativeMode]] = [[.lite, .full, .system], [.liteRG, .fullRG], [.v3, .v4, .bbr]]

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
        VStack(alignment: .leading, spacing: 5) {
            Text("Upscaler").font(.subheadline.weight(.medium)).foregroundStyle(.secondary)
            Button { expanded.toggle() } label: {
                HStack {
                    title(library.mode).lineLimit(1)
                    Spacer(minLength: 4)
                    Image(systemName: "chevron.up.chevron.down").font(.caption.bold())
                }
                .frame(maxWidth: .infinity)
                .contentShape(Rectangle())
            }
            .buttonStyle(.bordered)
            .accessibilityLabel("Upscaler")
            .accessibilityValue(title(library.mode))
            if !available(library.mode) {
                Text(library.probing ? "Checking GPU…" : "Unavailable · Using system MetalFX")
                    .font(.caption).foregroundStyle(.secondary)
            }
        }
        .frame(width: 212)
        .popover(isPresented: $expanded, attachmentAnchor: .point(UnitPoint(x: 0.04, y: 1)), arrowEdge: .bottom) {
            choices
        }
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
