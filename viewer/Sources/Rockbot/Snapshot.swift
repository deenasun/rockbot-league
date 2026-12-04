import AppKit
import SwiftUI
import RockbotKit

/// `Rockbot --snapshot <folder>` draws each screen with made-up data and saves it as a PNG. This lets you check the
/// layout without opening a window, taking focus, connecting to the sim server or reading a real recording.
@MainActor
enum Snapshot {
    static let size = CGSize(width: 1320, height: 840)
    static let root = URL(fileURLWithPath: "/Users/example/Documents/rockbot-league")

    static func run(into folder: URL) {
        try? FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        func save<V: View>(_ name: String, _ view: V) {
            render(view, to: folder.appendingPathComponent("\(name).png"))
        }

        let state = Sample.state
        let frames = Dictionary(uniqueKeysWithValues: Sample.info.cameras.map { ($0, SampleFrames.frame($0, state: state, size: CGSize(width: 640, height: 480))) })
        let feeds = Dictionary(uniqueKeysWithValues: Sample.info.cameras.map { ($0, CameraFeed(name: $0, image: frames[$0] ?? nil, fps: 20)) })
        let trail = stride(from: 0.0, through: state.time, by: 0.05).compactMap { Sample.trajectory.sample(at: $0)?.robot.position }
        let liveState = LiveScreenState(connected: true, info: Sample.info, state: state, cameras: Sample.info.cameras, layout: .grid,
                                        focused: "overhead", speed: 1, sceneChoice: state.scene, seedChoice: state.seed,
                                        checkpoint: Sample.info.checkpoints.first, command: state.command, gamepad: nil, trail: trail, error: nil)
        save("live-grid", window(.live, connected: true) { LiveScreen(state: liveState, feeds: feeds, actions: LiveActions(), live: false) })

        var driving = liveState
        driving.state = Sample.state(at: state.time, mode: "drive")
        driving.state?.recording = true
        driving.layout = .focus
        driving.focused = "chase"
        driving.command = Twist(linear: 0.12, angular: -0.4)
        driving.gamepad = "Xbox Wireless Controller"
        save("live-focus", window(.live, connected: true) { LiveScreen(state: driving, feeds: feeds, actions: LiveActions(), live: false) })

        var five = liveState
        let fiveCameras = Sample.info.cameras + ["goal"]
        five.info?.cameras = fiveCameras
        five.cameras = fiveCameras
        var fiveFeeds = feeds
        fiveFeeds["goal"] = CameraFeed(name: "goal", image: SampleFrames.frame("goal", state: state, size: CGSize(width: 640, height: 480)), fps: 20)
        save("live-five-cameras", window(.live, connected: true) { LiveScreen(state: five, feeds: fiveFeeds, actions: LiveActions(), live: false) })

        let offline = LiveScreenState(connected: false, info: nil, state: nil, cameras: EpisodeLibrary.cameraOrder, layout: .grid,
                                      focused: "overhead", speed: 1, sceneChoice: "", seedChoice: 0, checkpoint: nil, command: .zero,
                                      gamepad: nil, trail: [], error: nil)
        save("live-offline", window(.live, connected: false) { LiveScreen(state: offline, feeds: [:], actions: LiveActions(), live: false) })

        let episode = Sample.episodes[0]
        let replayTime = 6.2
        let replayState = Sample.state(at: replayTime, mode: "autopilot")
        let posters = Dictionary(uniqueKeysWithValues: Sample.info.cameras.compactMap { camera in
            SampleFrames.frame(camera, state: replayState, size: CGSize(width: 640, height: 480)).map { (camera, $0) }
        })
        let replay = ReplayScreenState(root: root, groups: EpisodeLibrary.groups(Sample.episodes), scanned: true, selection: episode.id,
                                       episode: episode, trajectory: Sample.trajectory, time: replayTime,
                                       duration: max(Sample.trajectory.duration, episode.meta.duration ?? 0), playing: false, rate: 1)
        save("replay", window(.replay, connected: true) {
            ReplayScreen(state: replay, players: [:], posters: posters, actions: ReplayActions(), live: false)
        })
        let empty = ReplayScreenState(root: root, groups: [], scanned: true, selection: nil, episode: nil, trajectory: nil, time: 0,
                                      duration: 0, playing: false, rate: 1)
        save("replay-empty", window(.replay, connected: true) {
            ReplayScreen(state: empty, players: [:], posters: [:], actions: ReplayActions(), live: false)
        })

        var data: [String: RunData] = [:]
        for run in Sample.runs { data[run.name] = Sample.runData(run.name) }
        var thumbnails: [URL: CGImage] = [:]
        for entry in data["flow-v1"]?.media ?? [] {
            let trajectory = Sample.rollout(for: entry)
            let last = trajectory.sample(at: trajectory.duration)
            let scene = MapScene(robot: last?.robot, ball: last?.ball, defender: last?.defender, robotPath: trajectory.robot.map(\.position),
                                 ballPath: trajectory.ball, scored: last.map { goalScored($0.ball) } ?? false)
            let renderer = ImageRenderer(content: MiniMap(scene: scene).padding(6).frame(width: 320, height: 240).background(Color.black))
            renderer.scale = 1
            thumbnails[entry.url] = renderer.cgImage
        }
        let runs = RunsScreenState(root: root, runs: Sample.runs, scanned: true, selected: ["flow-v1", "mse-v1"], focused: "flow-v1",
                                   data: data, colors: RunsModel.colors(Sample.runs), tab: .charts, smoothing: 0, logScale: false,
                                   playing: nil, thumbnails: thumbnails)
        save("runs-charts", window(.runs, connected: true) { RunsScreen(state: runs, player: nil, actions: RunsActions(), live: false) })
        var smoothed = runs
        smoothed.smoothing = 0.9
        smoothed.logScale = true
        save("runs-charts-smoothed", window(.runs, connected: true) { RunsScreen(state: smoothed, player: nil, actions: RunsActions(), live: false) })
        var media = runs
        media.tab = .media
        save("runs-media", window(.runs, connected: true) { RunsScreen(state: media, player: nil, actions: RunsActions(), live: false) })
        var watching = media
        watching.playing = data["flow-v1"]?.media.first { $0.key == "eval/wrong_side" && $0.step == 8000 }
        save("runs-player", window(.runs, connected: true) { RunsScreen(state: watching, player: nil, actions: RunsActions(), live: false) })
        var summary = runs
        summary.tab = .summary
        save("runs-summary", window(.runs, connected: true) { RunsScreen(state: summary, player: nil, actions: RunsActions(), live: false) })

        render(AppIconView(), scale: 0.5, to: folder.appendingPathComponent("icon.png"))
        print("snapshots in \(folder.path)")
    }

    /// The whole window as the app draws it: the top bar above one section.
    static func window<Content: View>(_ section: AppSection, connected: Bool, @ViewBuilder content: () -> Content) -> some View {
        VStack(spacing: 0) {
            TopBar(section: section, serverText: LiveModel.defaultServer, connected: connected, root: root, live: false,
                   choose: { _ in }, setServer: { _ in })
            Rule(vertical: false)
            content()
        }
        .background(Theme.background)
        .foregroundStyle(Theme.text)
        .frame(width: size.width, height: size.height)
    }

    /// Every icon size macOS expects in an .iconset folder, which iconutil packs into AppIcon.icns.
    static func iconset(into folder: URL) {
        try? FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        for points in [16, 32, 128, 256, 512] {
            for scale in [1, 2] {
                let renderer = ImageRenderer(content: AppIconView())
                renderer.scale = CGFloat(points * scale) / 1024
                let name = "icon_\(points)x\(points)\(scale == 2 ? "@2x" : "").png"
                if let image = renderer.cgImage {
                    try? NSBitmapImageRep(cgImage: image).representation(using: .png, properties: [:])?.write(to: folder.appendingPathComponent(name))
                }
            }
        }
    }

    static func render<V: View>(_ view: V, scale: CGFloat = 2, to url: URL) {
        let framed = view.environment(\.colorScheme, .dark)
        // System colors that adapt to light and dark mode follow the drawing appearance, not SwiftUI's color scheme.
        NSAppearance(named: .darkAqua)!.performAsCurrentDrawingAppearance {
            let renderer = ImageRenderer(content: framed)
            renderer.scale = scale
            guard let image = renderer.cgImage else {
                print("could not render \(url.lastPathComponent)")
                return
            }
            try? NSBitmapImageRep(cgImage: image).representation(using: .png, properties: [:])?.write(to: url)
        }
    }
}
