import AVFoundation
import SwiftUI
import RockbotKit

/// Recorded episodes under data/raw, and one episode playing: every camera's mp4 follows one clock, so the videos,
/// the slider and the map marker show the same instant.
@MainActor @Observable
final class ReplayModel {
    let root: URL
    private(set) var episodes: [Episode] = []
    private(set) var scanned = false
    private(set) var selection: String?
    private(set) var trajectory: Trajectory?
    private(set) var players: [String: AVPlayer] = [:]
    private(set) var time = 0.0
    private(set) var playing = false
    private(set) var rate = 1.0

    @ObservationIgnored private var clock: Task<Void, Never>?
    @ObservationIgnored private var refresher: Task<Void, Never>?
    @ObservationIgnored private var playStart = (wall: Date(), time: 0.0)
    @ObservationIgnored private var resumeAfterScrub = false

    init(root: URL) {
        self.root = root
    }

    var groups: [EpisodeGroup] { EpisodeLibrary.groups(episodes) }
    var episode: Episode? { episodes.first { $0.id == selection } }
    var duration: Double { max(episode?.meta.duration ?? 0, trajectory?.duration ?? 0) }

    /// The section came on screen: list the episodes now and every few seconds while it stays.
    func appear() {
        guard refresher == nil else { return }
        refresher = Task { [weak self] in
            while !Task.isCancelled {
                await self?.scan()
                try? await Task.sleep(for: .seconds(4))
            }
        }
    }

    func disappear() {
        pause()
        refresher?.cancel()
        refresher = nil
    }

    func scan() async {
        let root = self.root
        // Off the main thread: the first read of ~/Documents can wait on the system's folder-access prompt.
        let found = await Task.detached { EpisodeLibrary.scan(root: root) }.value
        if found != episodes { episodes = found }
        scanned = true
        if selection == nil || episode == nil, let first = found.first { select(first.id) }
    }

    func select(_ id: String) {
        guard id != selection || players.isEmpty && trajectory == nil else { return }
        pause()
        selection = id
        time = 0
        trajectory = nil
        guard let episode else {
            players = [:]
            return
        }
        let url = episode.trajectoryURL
        Task { [weak self] in
            let loaded = await Task.detached { (try? Data(contentsOf: url)).flatMap { Trajectory(json: $0) } }.value
            if self?.selection == id { self?.trajectory = loaded }
        }
        var players: [String: AVPlayer] = [:]
        for video in episode.videos {
            let player = AVPlayer(url: video.url)
            player.isMuted = true
            player.actionAtItemEnd = .pause
            players[video.camera] = player
        }
        self.players = players
    }

    func togglePlay() {
        playing ? pause() : play()
    }

    func play() {
        guard duration > 0 else { return }
        if time >= duration - 0.01 { seek(0, final: true) }
        playing = true
        playStart = (Date(), time)
        for player in players.values { player.rate = Float(rate) }
        clock?.cancel()
        clock = Task { [weak self] in
            while !Task.isCancelled {
                try? await Task.sleep(for: .milliseconds(33))
                self?.tick()
            }
        }
    }

    func pause() {
        guard playing else { return }
        playing = false
        clock?.cancel()
        clock = nil
        for player in players.values { player.pause() }
        align(tolerance: .zero)
    }

    /// Dragging the slider pauses; letting go resumes if it was playing.
    func seek(_ target: Double, final: Bool) {
        if playing {
            resumeAfterScrub = !final
            pause()
        }
        time = min(max(0, target), duration)
        align(tolerance: final ? .zero : CMTime(seconds: 0.1, preferredTimescale: 600))
        if final && resumeAfterScrub {
            resumeAfterScrub = false
            play()
        }
    }

    func setRate(_ value: Double) {
        rate = value
        if playing {
            playStart = (Date(), time)
            for player in players.values { player.rate = Float(value) }
        }
    }

    private func tick() {
        guard playing else { return }
        let now = playStart.time + Date().timeIntervalSince(playStart.wall) * rate
        if now >= duration {
            time = duration
            pause()
            return
        }
        time = now
        // Each video follows the clock; one that drifts more than a few frames is put back.
        for player in players.values where player.currentItem?.status == .readyToPlay {
            let end = player.currentItem?.duration.seconds ?? 0
            if now >= end { continue }
            if abs(player.currentTime().seconds - now) > 0.15 {
                player.seek(to: CMTime(seconds: now, preferredTimescale: 600), toleranceBefore: .zero, toleranceAfter: .zero)
            }
            if player.rate == 0 { player.rate = Float(rate) }
        }
    }

    private func align(tolerance: CMTime) {
        let target = CMTime(seconds: time, preferredTimescale: 600)
        for player in players.values {
            player.seek(to: target, toleranceBefore: tolerance, toleranceAfter: tolerance)
        }
    }
}
