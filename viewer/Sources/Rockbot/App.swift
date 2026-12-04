import AppKit
import SwiftUI
import RockbotKit

@main
struct RockbotApp: App {
    @State private var model: AppModel
    @NSApplicationDelegateAdaptor(AppDelegate.self) private var delegate

    init() {
        // Modes with no window: draw the icon or the screens to PNG files and exit before any window opens.
        let arguments = CommandLine.arguments
        if let index = arguments.firstIndex(of: "--icon") {
            let folder = arguments.dropFirst(index + 1).first ?? "AppIcon.iconset"
            MainActor.assumeIsolated { Snapshot.iconset(into: URL(fileURLWithPath: folder)) }
            exit(0)
        }
        if let index = arguments.firstIndex(of: "--snapshot") {
            let folder = arguments.dropFirst(index + 1).first ?? "snapshots"
            MainActor.assumeIsolated { Snapshot.run(into: URL(fileURLWithPath: folder)) }
            exit(0)
        }
        _model = State(initialValue: AppModel())
    }

    var body: some Scene {
        Window("Rockbot", id: "main") {
            RootView()
                .environment(model)
                .preferredColorScheme(.dark)
        }
        .windowStyle(.hiddenTitleBar)
        .defaultSize(width: 1320, height: 840)
        .commands {
            CommandGroup(replacing: .newItem) {}
        }
    }
}

final class AppDelegate: NSObject, NSApplicationDelegate {
    func applicationDidFinishLaunching(_ notification: Notification) {
        // Without this, running outside an app bundle (swift run) starts a background process with no Dock icon.
        // Don't call NSApp.activate here: a window that grabs focus at launch swallows whatever you are typing elsewhere.
        NSApp.setActivationPolicy(.regular)
        NSApp.appearance = NSAppearance(named: .darkAqua)
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { true }
}

enum AppSection: String, CaseIterable {
    case live, replay, runs

    var title: String { rawValue.capitalized }
}

@MainActor @Observable
final class AppModel {
    private(set) var section: AppSection = .live
    let root: URL
    let live = LiveModel()
    let replay: ReplayModel
    let runs: RunsModel

    @ObservationIgnored private var windowShown = true
    @ObservationIgnored private var keyMonitor: Any?

    init() {
        root = Workspace.root()
        replay = ReplayModel(root: root)
        runs = RunsModel(root: root)
        // Set ROCKBOT_SECTION=replay or ROCKBOT_SECTION=runs to open that section first.
        if let name = ProcessInfo.processInfo.environment["ROCKBOT_SECTION"], let section = AppSection(rawValue: name) {
            self.section = section
        }
        live.start()
        installMonitors()
        apply()
    }

    func show(_ section: AppSection) {
        self.section = section
        apply()
    }

    /// Called with false when the window is minimized or the app is hidden, and with true when it comes back.
    func setWindowShown(_ shown: Bool) {
        windowShown = shown
        apply()
    }

    private func apply() {
        live.setVisible(section == .live && windowShown)
        if section == .replay { replay.appear() } else { replay.disappear() }
        if section == .runs { runs.appear() } else { runs.disappear() }
    }

    private func installMonitors() {
        keyMonitor = NSEvent.addLocalMonitorForEvents(matching: [.keyDown, .keyUp]) { [weak self] event in
            let used = MainActor.assumeIsolated { () -> Bool in
                // Leave keys alone while the user types in a text field, such as the server address or the seed.
                guard let self, !(event.window?.firstResponder is NSText) else { return false }
                return self.handle(event)
            }
            return used ? nil : event
        }
        NotificationCenter.default.addObserver(forName: NSApplication.didResignActiveNotification, object: nil, queue: .main) { [weak self] _ in
            MainActor.assumeIsolated { self?.live.releaseKeys() }
        }
    }

    private func handle(_ event: NSEvent) -> Bool {
        switch section {
        case .live:
            return live.handleKey(event)
        case .replay:
            guard event.type == .keyDown, event.charactersIgnoringModifiers == " " else { return false }
            replay.togglePlay()
            return true
        case .runs:
            guard event.type == .keyDown, event.keyCode == 53, runs.playing != nil else { return false }
            runs.close()
            return true
        }
    }
}

struct RootView: View {
    @Environment(AppModel.self) private var model
    @Environment(\.scenePhase) private var scenePhase

    var body: some View {
        GeometryReader { geometry in
            VStack(spacing: 0) {
                TopBar(section: model.section, serverText: model.live.serverText, connected: model.live.connected, root: model.root,
                       live: true, height: max(30, geometry.safeAreaInsets.top), choose: model.show, setServer: model.live.setServer)
                Rule(vertical: false)
                switch model.section {
                case .live: LiveContainer(model: model.live)
                case .replay: ReplayContainer(model: model.replay)
                case .runs: RunsContainer(model: model.runs)
                }
            }
            // The title bar is hidden, and the app's top bar takes its place next to the window buttons.
            .ignoresSafeArea(.container, edges: .top)
        }
        .background(Theme.background)
        .foregroundStyle(Theme.text)
        .tint(Theme.accent)
        .frame(minWidth: 1120, minHeight: 700)
        .onChange(of: scenePhase) { _, phase in model.setWindowShown(phase != .background) }
    }
}

struct TopBar: View {
    var section: AppSection
    var serverText: String
    var connected: Bool
    var root: URL
    var live: Bool
    var height: CGFloat = 36
    var choose: @MainActor (AppSection) -> Void
    var setServer: @MainActor (String) -> Void

    var body: some View {
        HStack(spacing: 12) {
            // Leave room for the window's close, minimize and zoom buttons, which sit on this bar.
            if live { Color.clear.frame(width: 66, height: 1) }
            AppMark(size: 20)
            Text("Rockbot").font(Fonts.ui(13, .semibold)).foregroundStyle(Theme.text)
            Segmented(items: AppSection.allCases.map { SegmentItem(id: $0.rawValue, title: $0.title) }, selected: section.rawValue,
                      identifier: "section") { id in choose(AppSection(rawValue: id) ?? .live) }
                .padding(.leading, 6)
            Spacer()
            if section == .live {
                Eyebrow(text: "server")
                FieldBox(text: serverText, live: live, identifier: "server", width: 220, submit: setServer)
                HStack(spacing: 6) {
                    Circle().fill(connected ? Theme.good : Theme.bad).frame(width: 7, height: 7)
                    Text(connected ? "Connected" : "Offline").font(Fonts.mono(11)).foregroundStyle(connected ? Theme.good : Theme.muted)
                }
                .frame(width: 92, alignment: .leading)
                .accessibilityElement(children: .combine)
                .accessibilityIdentifier("connection")
            } else {
                Text(Workspace.display(root)).font(Fonts.mono(10.5)).foregroundStyle(Theme.faint).lineLimit(1)
            }
        }
        .padding(.horizontal, 12)
        .frame(height: height)
        .background {
            if live { WindowDragArea() } else { Theme.background }
        }
    }
}

/// Dragging an empty part of the top bar moves the window, like a title bar.
struct WindowDragArea: NSViewRepresentable {
    final class DragView: NSView {
        override var mouseDownCanMoveWindow: Bool { true }

        override func mouseDown(with event: NSEvent) {
            if event.clickCount == 2 {
                window?.zoom(nil)
            } else {
                window?.performDrag(with: event)
            }
        }
    }

    func makeNSView(context: Context) -> NSView {
        let view = DragView()
        view.wantsLayer = true
        view.layer?.backgroundColor = NSColor(Theme.background).cgColor
        return view
    }

    func updateNSView(_ view: NSView, context: Context) {}
}

struct LiveContainer: View {
    var model: LiveModel

    var body: some View {
        LiveScreen(state: LiveScreenState(connected: model.connected, info: model.info, state: model.state, cameras: model.cameras,
                                          layout: model.layout, focused: model.focused, speed: model.speed, sceneChoice: model.sceneChoice,
                                          seedChoice: model.seedChoice, checkpoint: model.shownCheckpoint, command: model.command,
                                          gamepad: model.gamepadName, trail: model.trail, error: model.error),
                   feeds: model.feeds,
                   actions: LiveActions(chooseScene: model.chooseScene, setSeed: model.setSeed, reset: model.reset, togglePause: model.togglePause,
                                        step: model.step, setSpeed: model.setSpeed, toggleRecord: model.toggleRecord, setMode: model.setMode,
                                        chooseCheckpoint: model.chooseCheckpoint, setLayout: model.setLayout, select: model.select,
                                        focus: model.focus),
                   live: true)
    }
}

struct ReplayContainer: View {
    var model: ReplayModel

    var body: some View {
        ReplayScreen(state: ReplayScreenState(root: model.root, groups: model.groups, scanned: model.scanned, selection: model.selection,
                                              episode: model.episode, trajectory: model.trajectory, time: model.time,
                                              duration: model.duration, playing: model.playing, rate: model.rate),
                     players: model.players, posters: [:],
                     actions: ReplayActions(select: model.select, togglePlay: model.togglePlay, seek: model.seek, setRate: model.setRate),
                     live: true)
    }
}

struct RunsContainer: View {
    var model: RunsModel

    var body: some View {
        RunsScreen(state: RunsScreenState(root: model.root, runs: model.runs, scanned: model.scanned, selected: model.selected,
                                          focused: model.focused, data: model.data, colors: model.colors, tab: model.tab,
                                          smoothing: model.smoothing, logScale: model.logScale, playing: model.playing,
                                          thumbnails: model.thumbnails),
                   player: model.player,
                   actions: RunsActions(toggle: model.toggle, focus: model.focus, setTab: model.setTab, setSmoothing: model.setSmoothing,
                                        toggleLog: model.toggleLog, open: model.open, close: model.close, step: model.step,
                                        thumbnail: model.thumbnail),
                   live: true)
    }
}
