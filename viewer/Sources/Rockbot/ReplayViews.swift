import AVFoundation
import SwiftUI
import RockbotKit

struct ReplayScreenState {
    var root: URL
    var groups: [EpisodeGroup]
    var scanned: Bool
    var selection: String?
    var episode: Episode?
    var trajectory: Trajectory?
    var time: Double
    var duration: Double
    var playing: Bool
    var rate: Double
}

struct ReplayActions {
    var select: @MainActor (String) -> Void = { _ in }
    var togglePlay: @MainActor () -> Void = {}
    var seek: @MainActor (Double, Bool) -> Void = { _, _ in }
    var setRate: @MainActor (Double) -> Void = { _ in }
}

struct ReplayScreen: View {
    var state: ReplayScreenState
    var players: [String: AVPlayer]
    var posters: [String: CGImage]
    var actions: ReplayActions
    var live: Bool

    var body: some View {
        HStack(spacing: 0) {
            EpisodeList(state: state, select: actions.select, live: live)
                .frame(width: 250)
            Rule()
            VStack(spacing: 0) {
                if let episode = state.episode {
                    VideoGrid(cameras: episode.videos.map(\.camera), players: players, posters: posters, live: live)
                        .padding(10)
                } else {
                    Color.clear
                }
                Rule(vertical: false)
                Transport(state: state, actions: actions)
            }
            Rule()
            ReplaySide(state: state)
                .frame(width: 330)
        }
    }
}

struct EpisodeList: View {
    var state: ReplayScreenState
    var select: (String) -> Void
    var live: Bool

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            HStack {
                Eyebrow(text: "episodes")
                Spacer()
                Text("\(state.groups.reduce(0) { $0 + $1.episodes.count })").font(Fonts.mono(10)).foregroundStyle(Theme.faint)
            }
            .padding(.horizontal, 12)
            .frame(height: 34)
            Rule(vertical: false)
            if state.groups.isEmpty {
                VStack(alignment: .leading, spacing: 6) {
                    Text(state.scanned ? "No episodes" : "Reading…").font(Fonts.ui(12)).foregroundStyle(Theme.muted)
                    Text(Workspace.display(Workspace.raw(state.root))).font(Fonts.mono(10)).foregroundStyle(Theme.faint).lineLimit(2)
                }
                .padding(12)
                Spacer()
            } else if live {
                ScrollView { rows }
            } else {
                rows.topClipped()
            }
        }
        .background(Theme.panel)
    }

    private var rows: some View {
        LazyVStack(alignment: .leading, spacing: 0) {
            ForEach(Array(state.groups.enumerated()), id: \.element.id) { index, group in
                if index == 0 || state.groups[index - 1].collection != group.collection {
                    Eyebrow(text: group.collection, color: Theme.text)
                        .padding(.horizontal, 12)
                        .padding(.top, index == 0 ? 10 : 16)
                        .padding(.bottom, 4)
                }
                HStack(spacing: 6) {
                    Text(group.scene).font(Fonts.mono(11)).foregroundStyle(Theme.muted)
                    Spacer()
                    let wins = group.episodes.filter { $0.meta.success == true }.count
                    Text("\(wins)/\(group.episodes.count)").font(Fonts.mono(10)).foregroundStyle(Theme.faint)
                }
                .padding(.horizontal, 12)
                .padding(.vertical, 4)
                ForEach(group.episodes) { episode in
                    EpisodeRow(episode: episode, selected: episode.id == state.selection) { select(episode.id) }
                }
            }
        }
        .padding(.bottom, 10)
    }
}

struct EpisodeRow: View {
    var episode: Episode
    var selected: Bool
    var action: () -> Void

    var body: some View {
        Button(action: action) {
            HStack(spacing: 8) {
                Image(systemName: episode.meta.success == true ? "checkmark.circle.fill" : (episode.meta.success == false ? "xmark.circle.fill" : "circle.dashed"))
                    .font(.system(size: 11))
                    .foregroundStyle(episode.meta.success == true ? Theme.good : (episode.meta.success == false ? Theme.bad : Theme.faint))
                Text(episode.number).font(Fonts.mono(12)).foregroundStyle(Theme.text)
                Spacer()
                Text(episode.meta.duration.map { String(format: "%.1f s", $0) } ?? "—")
                    .font(Fonts.mono(11))
                    .foregroundStyle(Theme.muted)
            }
            .padding(.leading, 20)
            .padding(.trailing, 12)
            .frame(height: 26)
            .background(selected ? Theme.accent.opacity(0.16) : Color.clear)
            .overlay(alignment: .leading) {
                if selected { Rectangle().fill(Theme.accent).frame(width: 2) }
            }
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .accessibilityIdentifier("episode-\(episode.id)")
    }
}

struct VideoGrid: View {
    var cameras: [String]
    var players: [String: AVPlayer]
    var posters: [String: CGImage]
    var live: Bool

    private let gap: CGFloat = 8

    var body: some View {
        GeometryReader { geometry in
            let size = geometry.size
            let columns = TileLayout.columns(cameras.count, in: size, gap: gap)
            let rows = max(1, (cameras.count + columns - 1) / columns)
            let width = TileLayout.tileWidth(cameras.count, columns: columns, in: size, gap: gap)
            VStack(spacing: gap) {
                if cameras.isEmpty {
                    Image(systemName: "film").font(.system(size: 24, weight: .light)).foregroundStyle(Theme.faint)
                }
                ForEach(0..<(cameras.isEmpty ? 0 : rows), id: \.self) { row in
                    HStack(spacing: gap) {
                        ForEach(cameras[(row * columns)..<min(cameras.count, row * columns + columns)], id: \.self) { camera in
                            VideoTile(camera: camera, player: players[camera], poster: posters[camera], live: live)
                                .frame(width: width, height: width * 3 / 4)
                        }
                    }
                }
            }
            .frame(width: size.width, height: size.height)
        }
    }
}

struct VideoTile: View {
    var camera: String
    var player: AVPlayer?
    var poster: CGImage?
    var live: Bool

    var body: some View {
        ZStack {
            Color.black
            if live, let player {
                PlayerLayerView(player: player)
            } else if let poster {
                Image(decorative: poster, scale: 1).resizable().aspectRatio(contentMode: .fit)
            } else {
                Image(systemName: "video.slash").font(.system(size: 20, weight: .light)).foregroundStyle(Theme.faint)
            }
        }
        .overlay(alignment: .topLeading) {
            Text(camera.uppercased())
                .font(Fonts.label(9.5))
                .tracking(0.8)
                .foregroundStyle(Theme.text)
                .padding(.horizontal, 5)
                .padding(.vertical, 2)
                .background(.black.opacity(0.55), in: RoundedRectangle(cornerRadius: 3))
                .padding(6)
        }
        .clipShape(RoundedRectangle(cornerRadius: 5))
        .overlay(RoundedRectangle(cornerRadius: 5).stroke(Theme.border, lineWidth: 1))
    }
}

struct Transport: View {
    var state: ReplayScreenState
    var actions: ReplayActions

    var body: some View {
        HStack(spacing: 12) {
            Button(action: actions.togglePlay) {
                Image(systemName: state.playing ? "pause.fill" : "play.fill").frame(width: 14)
            }
            .buttonStyle(ToolButtonStyle(active: state.playing))
            .disabled(state.duration <= 0)
            .accessibilityIdentifier("play")
            Text("\(TimeText.format(state.time)) / \(TimeText.format(state.duration))")
                .font(Fonts.mono(11.5))
                .foregroundStyle(Theme.text)
                .frame(width: 112, alignment: .leading)
                .accessibilityIdentifier("replay-time")
            Timeline(time: state.time, duration: state.duration, markers: state.episode?.meta.scoreTime.map { [$0] } ?? [], seek: actions.seek)
            Segmented(items: [SegmentItem(id: "0.5", title: "½×"), SegmentItem(id: "1", title: "1×"), SegmentItem(id: "2", title: "2×")],
                      selected: Format.number(state.rate), identifier: "rate") { id in if let rate = Double(id) { actions.setRate(rate) } }
        }
        .padding(.horizontal, 12)
        .frame(height: 48)
        .background(Theme.panel)
    }
}

/// The right column: the trajectory with the marker at the slider's time, the episode's meta.json, and the state at
/// that time.
struct ReplaySide: View {
    var state: ReplayScreenState

    var body: some View {
        let trajectory = state.trajectory ?? .empty
        let now = trajectory.sample(at: state.time)
        let scored = now.map { goalScored($0.ball) } ?? false
        VStack(spacing: 8) {
            Panel(title: "trajectory") {
                MiniMap(scene: MapScene(robot: now?.robot, ball: now?.ball, defender: now?.defender,
                                        robotPath: trajectory.robot.map(\.position), ballPath: trajectory.ball,
                                        defenderPath: trajectory.hasDefender ? trajectory.defender.compactMap { $0?.position } : [],
                                        scored: scored))
                    .frame(maxWidth: .infinity)
            }
            Panel(title: "at \(String(format: "%.2f s", state.time))") {
                VStack(alignment: .leading, spacing: 5) {
                    ReadoutRow(label: "robot", value: now.map { String(format: "%+.3f  %+.3f  %+6.1f°", $0.robot.x, $0.robot.y, $0.robot.theta * 180 / .pi) } ?? "—",
                               color: Theme.robot)
                    ReadoutRow(label: "ball", value: now.map { String(format: "%+.3f  %+.3f", $0.ball.x, $0.ball.y) } ?? "—", color: Theme.ball)
                    ReadoutRow(label: "command", value: now.map { String(format: "%+.2f m/s  %+.2f rad/s", $0.command.linear, $0.command.angular) } ?? "—")
                    ReadoutRow(label: "goal", value: now == nil ? "—" : (scored ? "scored" : "no"), color: scored ? Theme.good : Theme.text)
                }
            }
            Panel(title: "episode") {
                VStack(alignment: .leading, spacing: 5) {
                    if let episode = state.episode {
                        ForEach(episode.meta.rows, id: \.self) { row in
                            ReadoutRow(label: row.label, value: row.value,
                                       color: row.label == "success" ? (row.value == "yes" ? Theme.good : Theme.bad) : Theme.text)
                        }
                    } else {
                        Text("—").font(Fonts.mono(11.5)).foregroundStyle(Theme.faint)
                    }
                }
            }
            Spacer(minLength: 0)
        }
        .padding(10)
    }
}
