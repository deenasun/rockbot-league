import AVFoundation
import SwiftUI
import RockbotKit

enum RunsTab: String, CaseIterable {
    case charts, media, summary

    var title: String { rawValue.capitalized }
}

/// The training runs: which ones are selected for the charts, their loaded files, and the media being watched.
@MainActor @Observable
final class RunsModel {
    let root: URL
    private(set) var runs: [RunInfo] = []
    private(set) var scanned = false
    private(set) var selected: [String] = []
    private(set) var focused: String?
    private(set) var data: [String: RunData] = [:]
    private(set) var playing: MediaEntry?
    private(set) var player: AVPlayer?
    private(set) var thumbnails: [URL: CGImage] = [:]
    var tab: RunsTab = .charts
    var smoothing = 0.0
    var logScale = false

    @ObservationIgnored private var fingerprints: [String: String] = [:]
    @ObservationIgnored private var pending: Set<URL> = []
    @ObservationIgnored private var refresher: Task<Void, Never>?
    @ObservationIgnored private var looper: AVPlayerLooper?

    init(root: URL) {
        self.root = root
    }

    var colors: [String: Color] { RunsModel.colors(runs) }

    /// Gives each run a color, counting from the oldest run, so a run keeps its color when new runs appear.
    static func colors(_ runs: [RunInfo]) -> [String: Color] {
        var colors: [String: Color] = [:]
        for (index, run) in runs.sorted(by: { $0.name < $1.name }).sorted(by: { $0.modified < $1.modified }).enumerated() {
            colors[run.name] = Theme.runColors[index % Theme.runColors.count]
        }
        return colors
    }

    var grid: MediaGrid { MediaGrid(focused.flatMap { data[$0]?.media } ?? []) }

    func appear() {
        guard refresher == nil else { return }
        refresher = Task { [weak self] in
            while !Task.isCancelled {
                await self?.refresh()
                try? await Task.sleep(for: .seconds(3))
            }
        }
    }

    func disappear() {
        refresher?.cancel()
        refresher = nil
        close()
    }

    /// Lists the runs and, off the main thread, reloads each selected run whose files changed.
    func refresh() async {
        let root = self.root
        let list = await Task.detached { RunLibrary.list(root: root) }.value
        if list != runs { runs = list }
        scanned = true
        selected.removeAll { name in !list.contains { $0.name == name } }
        if let focused, !selected.contains(focused) { self.focused = selected.last }
        if selected.isEmpty, let first = list.first(where: \.hasMetrics) ?? list.first {
            selected = [first.name]
            focused = first.name
        }
        for name in selected { await reload(name) }
    }

    private func reload(_ name: String) async {
        guard let run = runs.first(where: { $0.name == name }) else { return }
        let folder = run.folder
        let fingerprint = await Task.detached { RunLibrary.fingerprint(folder) }.value
        if fingerprints[name] == fingerprint && data[name] != nil { return }
        let loaded = await Task.detached { RunLibrary.load(run) }.value
        data[name] = loaded
        fingerprints[name] = fingerprint
    }

    func toggle(_ name: String) {
        if let index = selected.firstIndex(of: name) {
            selected.remove(at: index)
            if focused == name { focused = selected.last }
        } else {
            selected.append(name)
            focused = name
            Task { await reload(name) }
        }
    }

    func focus(_ name: String) {
        focused = name
    }

    func setTab(_ tab: RunsTab) {
        self.tab = tab
    }

    func setSmoothing(_ value: Double) {
        smoothing = value
    }

    func toggleLog() {
        logScale.toggle()
    }

    func open(_ entry: MediaEntry) {
        close()
        playing = entry
        if entry.kind == .video && entry.url.pathExtension.lowercased() != "gif" {
            let queue = AVQueuePlayer()
            queue.isMuted = true
            looper = AVPlayerLooper(player: queue, templateItem: AVPlayerItem(url: entry.url))
            queue.play()
            player = queue
        }
    }

    func close() {
        player?.pause()
        player = nil
        looper = nil
        playing = nil
    }

    /// The same media key at the previous step (-1) or the next step (+1).
    func step(_ offset: Int) {
        guard let playing, let next = grid.neighbor(of: playing, offset: offset) else { return }
        open(next)
    }

    func thumbnail(_ entry: MediaEntry) {
        guard thumbnails[entry.url] == nil, !pending.contains(entry.url) else { return }
        pending.insert(entry.url)
        Task { [weak self] in
            let image = await Thumbnails.make(url: entry.url, video: entry.kind == .video)
            self?.pending.remove(entry.url)
            if let image { self?.thumbnails[entry.url] = image }
        }
    }
}
