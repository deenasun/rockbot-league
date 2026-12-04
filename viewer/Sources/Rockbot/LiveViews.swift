import SwiftUI
import RockbotKit

/// Everything the Live screen shows, as plain values, so snapshots can fill it with sample data.
struct LiveScreenState {
    var connected: Bool
    var info: SimInfo?
    var state: SimState?
    var cameras: [String]
    var layout: CameraLayout
    var focused: String
    var speed: Double
    var sceneChoice: String
    var seedChoice: Int
    var checkpoint: String?
    var command: Twist
    var gamepad: String?
    var trail: [Position]
    var error: String?

    var mode: SimMode? { state.flatMap { SimMode(rawValue: $0.mode) } }
}

struct LiveActions {
    var chooseScene: @MainActor (String) -> Void = { _ in }
    var setSeed: @MainActor (Int) -> Void = { _ in }
    var reset: @MainActor () -> Void = {}
    var togglePause: @MainActor () -> Void = {}
    var step: @MainActor () -> Void = {}
    var setSpeed: @MainActor (Double) -> Void = { _ in }
    var toggleRecord: @MainActor () -> Void = {}
    var setMode: @MainActor (SimMode) -> Void = { _ in }
    var chooseCheckpoint: @MainActor (String) -> Void = { _ in }
    var setLayout: @MainActor (CameraLayout) -> Void = { _ in }
    var select: @MainActor (String) -> Void = { _ in }
    var focus: @MainActor (String) -> Void = { _ in }
}

struct LiveScreen: View {
    var state: LiveScreenState
    var feeds: [String: CameraFeed]
    var actions: LiveActions
    var live: Bool

    var body: some View {
        VStack(spacing: 0) {
            LiveControls(state: state, actions: actions, live: live)
            Rule(vertical: false)
            HStack(spacing: 0) {
                CameraGrid(cameras: state.cameras, feeds: feeds, layout: state.layout, focused: state.focused,
                           connected: state.connected, select: actions.select, focus: actions.focus, grid: { actions.setLayout(.grid) })
                    .padding(10)
                Rule()
                LiveSide(state: state, actions: actions, live: live)
                    .frame(width: 330)
            }
        }
    }
}

struct LiveControls: View {
    var state: LiveScreenState
    var actions: LiveActions
    var live: Bool

    private static let speeds: [(Double, String)] = [(0.25, "¼×"), (0.5, "½×"), (1, "1×"), (2, "2×"), (4, "4×")]

    var body: some View {
        let paused = state.state?.paused ?? false
        let recording = state.state?.recording ?? false
        let scenes = state.info?.scenes ?? []
        HStack(spacing: 8) {
            Eyebrow(text: "scene")
            Dropdown(title: state.sceneChoice.isEmpty ? "—" : state.sceneChoice, items: scenes.map { SegmentItem(id: $0, title: $0) },
                     selected: state.sceneChoice.isEmpty ? nil : state.sceneChoice, live: live, identifier: "scene", width: 128,
                     choose: actions.chooseScene)
            Eyebrow(text: "seed").padding(.leading, 4)
            HStack(spacing: 2) {
                Button { actions.setSeed(state.seedChoice - 1) } label: { Image(systemName: "minus") }
                    .buttonStyle(ToolButtonStyle())
                    .accessibilityIdentifier("seed-down")
                FieldBox(text: String(state.seedChoice), live: live, identifier: "seed", width: 52) { text in
                    if let seed = Int(text.trimmingCharacters(in: .whitespaces)) { actions.setSeed(seed) }
                }
                Button { actions.setSeed(state.seedChoice + 1) } label: { Image(systemName: "plus") }
                    .buttonStyle(ToolButtonStyle())
                    .accessibilityIdentifier("seed-up")
            }
            Button(action: actions.reset) { Label("Reset", systemImage: "arrow.counterclockwise") }
                .buttonStyle(ToolButtonStyle())
                .accessibilityIdentifier("reset")
            separator
            Button(action: actions.togglePause) {
                Label(paused ? "Resume" : "Pause", systemImage: paused ? "play.fill" : "pause.fill")
            }
            .buttonStyle(ToolButtonStyle(active: paused))
            .accessibilityIdentifier("pause")
            Button(action: actions.step) { Label("Step", systemImage: "forward.frame.fill") }
                .buttonStyle(ToolButtonStyle())
                .disabled(!paused)
                .accessibilityIdentifier("step")
            separator
            Eyebrow(text: "speed")
            Segmented(items: LiveControls.speeds.map { SegmentItem(id: Format.number($0.0), title: $0.1) }, selected: Format.number(state.speed),
                      identifier: "speed") { id in if let factor = Double(id) { actions.setSpeed(factor) } }
            separator
            Button(action: actions.toggleRecord) {
                HStack(spacing: 5) {
                    Circle().fill(recording ? Theme.background : Theme.record).frame(width: 8, height: 8)
                    Text(recording ? "Recording" : "Record")
                }
            }
            .buttonStyle(ToolButtonStyle(active: recording, tint: Theme.record))
            .accessibilityIdentifier("record")
            Spacer(minLength: 8)
            if let error = state.error {
                Text(error)
                    .font(Fonts.mono(11))
                    .foregroundStyle(Theme.bad)
                    .lineLimit(1)
                    .truncationMode(.tail)
                    .accessibilityIdentifier("error")
            }
            Segmented(items: [SegmentItem(id: "grid", title: "", symbol: "square.grid.2x2"),
                              SegmentItem(id: "focus", title: "", symbol: "rectangle.inset.topleft.filled")],
                      selected: state.layout.rawValue, identifier: "layout") { id in
                actions.setLayout(CameraLayout(rawValue: id) ?? .grid)
            }
        }
        .padding(.horizontal, 12)
        .frame(height: 42)
        .background(Theme.panel)
        .disabled(!state.connected)
    }

    private var separator: some View {
        Rule().frame(height: 20).padding(.horizontal, 2)
    }
}

/// The camera tiles, shown one of two ways. In the grid, a click picks the main camera and a double-click opens it
/// large. In the large view, the other cameras are thumbnails underneath: click one to swap, or click the large view
/// to go back to the grid.
struct CameraGrid: View {
    var cameras: [String]
    var feeds: [String: CameraFeed]
    var layout: CameraLayout
    var focused: String
    var connected: Bool
    var select: (String) -> Void
    var focus: (String) -> Void
    var grid: () -> Void

    private let gap: CGFloat = 8

    var body: some View {
        GeometryReader { geometry in
            if layout == .focus, cameras.contains(focused) {
                focusView(geometry.size)
            } else {
                gridView(geometry.size)
            }
        }
    }

    private func gridView(_ size: CGSize) -> some View {
        let columns = TileLayout.columns(cameras.count, in: size, gap: gap)
        let rows = max(1, (cameras.count + columns - 1) / columns)
        let width = TileLayout.tileWidth(cameras.count, columns: columns, in: size, gap: gap)
        return VStack(spacing: gap) {
            ForEach(0..<rows, id: \.self) { row in
                HStack(spacing: gap) {
                    ForEach(cameras[(row * columns)..<min(cameras.count, row * columns + columns)], id: \.self) { camera in
                        tile(camera, thumbnail: false, selected: camera == focused) { select(camera) }
                            .simultaneousGesture(TapGesture(count: 2).onEnded { focus(camera) })
                            .frame(width: width, height: width * 3 / 4)
                    }
                }
            }
        }
        .frame(width: size.width, height: size.height)
    }

    private func focusView(_ size: CGSize) -> some View {
        let stripHeight = min(108, max(60, size.height * 0.17))
        let largeHeight = max(0, size.height - stripHeight - gap)
        let largeWidth = min(size.width, largeHeight * 4 / 3)
        let thumbnailWidth = min(stripHeight * 4 / 3, (size.width - gap * CGFloat(max(0, cameras.count - 1))) / CGFloat(max(1, cameras.count)))
        return VStack(spacing: gap) {
            tile(focused, thumbnail: false, selected: false, action: grid)
                .frame(width: largeWidth, height: largeWidth * 3 / 4)
                .frame(maxWidth: .infinity, maxHeight: .infinity)
            HStack(spacing: gap) {
                ForEach(cameras, id: \.self) { camera in
                    tile(camera, thumbnail: true, selected: camera == focused) { focus(camera) }
                        .frame(width: thumbnailWidth, height: thumbnailWidth * 3 / 4)
                }
            }
            .frame(height: stripHeight)
        }
        .frame(width: size.width, height: size.height)
    }

    private func tile(_ camera: String, thumbnail: Bool, selected: Bool, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            if let feed = feeds[camera] {
                CameraTile(feed: feed, connected: connected, thumbnail: thumbnail, selected: selected)
            } else {
                CameraTile(feed: CameraFeed(name: camera), connected: connected, thumbnail: thumbnail, selected: selected)
            }
        }
        .buttonStyle(.plain)
        .accessibilityIdentifier("tile-\(camera)\(thumbnail ? "-thumbnail" : "")")
        .accessibilityValue("\(Int((feeds[camera]?.fps ?? 0).rounded())) fps")
    }
}

struct CameraTile: View {
    var feed: CameraFeed
    var connected: Bool
    var thumbnail = false
    var selected = false

    var body: some View {
        ZStack {
            Color.black
            if let image = feed.image {
                Image(decorative: image, scale: 1)
                    .resizable()
                    .interpolation(.medium)
                    .aspectRatio(contentMode: .fit)
                    .opacity(connected ? 1 : 0.3)
            } else {
                Image(systemName: "video.slash")
                    .font(.system(size: thumbnail ? 13 : 22, weight: .light))
                    .foregroundStyle(Theme.faint)
            }
        }
        .overlay(alignment: .topLeading) {
            Text(feed.name.uppercased())
                .font(Fonts.label(thumbnail ? 8 : 9.5))
                .tracking(0.8)
                .foregroundStyle(Theme.text)
                .padding(.horizontal, 5)
                .padding(.vertical, 2)
                .background(.black.opacity(0.55), in: RoundedRectangle(cornerRadius: 3))
                .padding(thumbnail ? 4 : 6)
        }
        .overlay(alignment: .topTrailing) {
            if !thumbnail && feed.fps > 0 {
                Text("\(Int(feed.fps.rounded())) fps")
                    .font(Fonts.mono(9.5))
                    .foregroundStyle(Theme.muted)
                    .padding(.horizontal, 5)
                    .padding(.vertical, 2)
                    .background(.black.opacity(0.55), in: RoundedRectangle(cornerRadius: 3))
                    .padding(6)
            }
        }
        .clipShape(RoundedRectangle(cornerRadius: 5))
        .overlay(RoundedRectangle(cornerRadius: 5).stroke(selected ? Theme.accent : Theme.border, lineWidth: selected ? 1.5 : 1))
        .contentShape(Rectangle())
    }
}

/// The right column: the map, the state readout, and the mode and drive controls.
struct LiveSide: View {
    var state: LiveScreenState
    var actions: LiveActions
    var live: Bool

    var body: some View {
        let sim = state.state
        VStack(spacing: 8) {
            Panel(title: "map") {
                if let paused = sim?.paused, paused { Eyebrow(text: "paused", color: Theme.plan) }
            } content: {
                MiniMap(scene: MapScene(field: sim?.field ?? .standard, robot: sim?.robot, ball: sim?.ball, defender: sim?.defender,
                                        plan: sim?.plan ?? [], samples: sim?.samples ?? [], trail: state.trail, scored: sim?.scored ?? false))
                    .frame(maxWidth: .infinity)
                    .opacity(state.connected ? 1 : 0.45)
            }
            Panel(title: "state") {
                VStack(alignment: .leading, spacing: 5) {
                    ReadoutRow(label: "time", value: sim.map { String(format: "%.2f s", $0.time) } ?? "—")
                    ReadoutRow(label: "robot", value: sim.map { String(format: "%+.3f  %+.3f  %+6.1f°", $0.robot.x, $0.robot.y, $0.robot.theta * 180 / .pi) } ?? "—",
                               color: Theme.robot)
                    ReadoutRow(label: "ball", value: sim.map { String(format: "%+.3f  %+.3f", $0.ball.x, $0.ball.y) } ?? "—", color: Theme.ball)
                    if let defender = sim?.defender {
                        ReadoutRow(label: "defender", value: String(format: "%+.3f  %+.3f  %+6.1f°", defender.x, defender.y, defender.theta * 180 / .pi),
                                   color: Theme.defender)
                    }
                    ReadoutRow(label: "goal", value: sim == nil ? "—" : (sim!.scored ? "scored" : "no"), color: sim?.scored == true ? Theme.good : Theme.text)
                        .accessibilityIdentifier("readout-goal")
                }
                .accessibilityElement(children: .contain)
                .accessibilityIdentifier("readout")
            }
            Panel(title: "control") {
                if let name = state.gamepad {
                    HStack(spacing: 4) {
                        Image(systemName: "gamecontroller.fill")
                        Text(name).lineLimit(1)
                    }
                    .font(Fonts.mono(10))
                    .foregroundStyle(Theme.muted)
                }
            } content: {
                VStack(alignment: .leading, spacing: 9) {
                    Segmented(items: SimMode.allCases.map { SegmentItem(id: $0.rawValue, title: $0.label) }, selected: state.mode?.rawValue,
                              identifier: "mode") { id in if let mode = SimMode(rawValue: id) { actions.setMode(mode) } }
                    HStack(spacing: 6) {
                        Eyebrow(text: "ckpt")
                        Dropdown(title: state.checkpoint.map(Checkpoint.label) ?? "none",
                                 items: (state.info?.checkpoints ?? []).map { SegmentItem(id: $0, title: Checkpoint.label($0)) },
                                 selected: state.checkpoint, live: live, identifier: "checkpoint", width: 236,
                                 choose: actions.chooseCheckpoint)
                            .disabled((state.info?.checkpoints ?? []).isEmpty)
                    }
                    .opacity(state.mode == .policy ? 1 : 0.55)
                    VStack(spacing: 6) {
                        CommandBar(label: "v", value: state.command.linear, limit: Field.maxLinear, unit: "m/s")
                        CommandBar(label: "ω", value: state.command.angular, limit: Field.maxAngular, unit: "rad/s")
                    }
                    .opacity(state.mode == .drive ? 1 : 0.55)
                    .accessibilityElement(children: .combine)
                    .accessibilityIdentifier("command")
                    .accessibilityValue(String(format: "%.2f %.2f", state.command.linear, state.command.angular))
                }
            }
            .disabled(!state.connected)
            Spacer(minLength: 0)
        }
        .padding(10)
    }
}

struct ReadoutRow: View {
    var label: String
    var value: String
    var color: Color = Theme.text

    var body: some View {
        HStack(alignment: .firstTextBaseline, spacing: 8) {
            Eyebrow(text: label).frame(width: 84, alignment: .leading)
            Text(value)
                .font(Fonts.mono(11.5))
                .foregroundStyle(color)
                .lineLimit(1)
            Spacer(minLength: 0)
        }
    }
}

/// Shows a command as a share of its limit, with a bar that grows left or right from the center.
struct CommandBar: View {
    var label: String
    var value: Double
    var limit: Double
    var unit: String

    var body: some View {
        HStack(spacing: 8) {
            Text(label).font(Fonts.mono(11.5, .semibold)).foregroundStyle(Theme.muted).frame(width: 12)
            GeometryReader { geometry in
                let half = geometry.size.width / 2
                let fraction = max(-1, min(1, value / limit))
                ZStack(alignment: .leading) {
                    RoundedRectangle(cornerRadius: 2).fill(Theme.control)
                    Rectangle()
                        .fill(Theme.accent)
                        .frame(width: abs(fraction) * half)
                        .offset(x: fraction >= 0 ? half : half - abs(fraction) * half)
                    Rectangle().fill(Theme.faint).frame(width: 1).offset(x: half)
                }
            }
            .frame(height: 8)
            Text(String(format: "%+.2f", value))
                .font(Fonts.mono(11.5))
                .foregroundStyle(Theme.text)
                .frame(width: 46, alignment: .trailing)
            Text(unit).font(Fonts.mono(9.5)).foregroundStyle(Theme.faint).frame(width: 32, alignment: .leading)
        }
    }
}
