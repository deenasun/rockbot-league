import AppKit
import GameController
import ImageIO
import SwiftUI
import RockbotKit

enum CameraLayout: String {
    case grid, focus
}

/// One camera's latest frame. Each tile watches only its own camera, so when four cameras update at 20 fps, only those
/// four images redraw, not the whole screen.
@MainActor @Observable
final class CameraFeed {
    let name: String
    var image: CGImage?
    var fps = 0.0

    init(name: String, image: CGImage? = nil, fps: Double = 0) {
        self.name = name
        self.image = image
        self.fps = fps
    }
}

/// The connection to the sim server. It asks for /state at 20 Hz, /frame for the camera tiles on screen, and /info every
/// few seconds. In Drive mode it also sends /cmd at 20 Hz from the keyboard or the gamepad.
@MainActor @Observable
final class LiveModel {
    static let defaultServer = "http://127.0.0.1:8765"

    private(set) var serverText: String
    private(set) var connected = false
    private(set) var info: SimInfo?
    private(set) var state: SimState?
    private(set) var feeds: [String: CameraFeed] = [:]
    private(set) var trail: [Position] = []
    private(set) var teleop = Teleop()
    private(set) var gamepadName: String?
    private(set) var error: String?
    private(set) var speed = 1.0
    private(set) var layout: CameraLayout = .grid
    private(set) var focused = "overhead"
    private(set) var sceneChoice = ""
    private(set) var seedChoice = 0
    private(set) var checkpoint: String?
    /// True when the Live section is on screen and the window is not minimized.
    private(set) var visible = true

    @ObservationIgnored private var client: SimClient?
    @ObservationIgnored private var generation = 0
    @ObservationIgnored private var tasks: [Task<Void, Never>] = []
    @ObservationIgnored private var frameTasks: [String: Task<Void, Never>] = [:]
    @ObservationIgnored private var errorTask: Task<Void, Never>?
    @ObservationIgnored private var lastStateTime = -1.0
    @ObservationIgnored private var lastEpisode = ""
    @ObservationIgnored private var activity: NSObjectProtocol?
    @ObservationIgnored private let gamepad = Gamepad()

    init() {
        let environment = ProcessInfo.processInfo.environment
        serverText = environment["ROCKBOT_SERVER"] ?? UserDefaults.standard.string(forKey: "server") ?? LiveModel.defaultServer
        client = SimClient.url(from: serverText).map { SimClient(base: $0) }
        for camera in EpisodeLibrary.cameraOrder { feeds[camera] = CameraFeed(name: camera) }
    }

    var cameras: [String] {
        let listed = info?.cameras ?? []
        return listed.isEmpty ? EpisodeLibrary.cameraOrder : listed
    }

    var mode: SimMode? { state.flatMap { SimMode(rawValue: $0.mode) } }

    /// The checkpoint shown in the picker. This is the one the server says it is running, matched to its /info entry, or
    /// else the one picked here for the next switch to Policy mode.
    var shownCheckpoint: String? {
        guard let running = state?.checkpoint else { return checkpoint }
        return info?.checkpoints.first { Checkpoint.same($0, running) } ?? running
    }

    /// In Drive mode this is the command the app sends. In other modes it is the command the server's controller applied.
    var command: Twist { mode == .drive ? teleop.command : (state?.command ?? .zero) }

    func start() {
        guard tasks.isEmpty else { return }
        tasks.append(Task { [weak self] in await self?.stateLoop() })
        tasks.append(Task { [weak self] in await self?.infoLoop() })
        tasks.append(Task { [weak self] in await self?.commandLoop() })
        for camera in cameras { startFrames(camera) }
    }

    func setVisible(_ value: Bool) {
        guard value != visible else { return }
        visible = value
        if !value {
            teleop.press(.stop)
            teleop.releaseAll()
        }
        updateActivity()
    }

    // MARK: Controls

    func setServer(_ text: String) {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard trimmed != serverText else { return }
        serverText = trimmed
        UserDefaults.standard.set(trimmed, forKey: "server")
        client = SimClient.url(from: trimmed).map { SimClient(base: $0) }
        generation += 1
        setConnected(false)
        info = nil
        state = nil
        trail = []
        for feed in feeds.values {
            feed.image = nil
            feed.fps = 0
        }
    }

    func chooseScene(_ scene: String) {
        sceneChoice = scene
        reset()
    }

    func setSeed(_ seed: Int) {
        seedChoice = max(0, seed)
        reset()
    }

    func reset() {
        let scene = sceneChoice.isEmpty ? nil : sceneChoice
        let seed = seedChoice
        send { try await $0.reset(scene: scene, seed: seed) }
    }

    func togglePause() {
        let paused = !(state?.paused ?? false)
        send { try await $0.pause(paused) }
    }

    func step() {
        send { try await $0.step() }
    }

    func setSpeed(_ factor: Double) {
        send { try await $0.speed(factor) } done: { [weak self] in self?.speed = factor }
    }

    func toggleRecord() {
        let on = !(state?.recording ?? false)
        send { try await $0.record(on) }
    }

    func setMode(_ mode: SimMode) {
        if mode == .policy && checkpoint == nil { checkpoint = Checkpoint.latest(info?.checkpoints ?? []) }
        let checkpoint = self.checkpoint
        if mode == .drive { teleop.press(.stop) }
        send { try await $0.mode(mode, checkpoint: checkpoint) }
    }

    func chooseCheckpoint(_ path: String) {
        checkpoint = path
        if self.mode == .policy {
            // Show the choice right away. The next /state reply confirms which file the server actually loaded.
            state?.checkpoint = path
            setMode(.policy)
        }
    }

    func setLayout(_ layout: CameraLayout) {
        self.layout = layout
    }

    /// The main camera, which is fetched at 20 fps.
    func select(_ camera: String) {
        focused = camera
    }

    func focus(_ camera: String) {
        focused = camera
        layout = .focus
    }

    // MARK: Keys

    /// Handle the turtlebot3_teleop_key letters and held arrow keys, in Drive mode only. Returns true if the key was used.
    func handleKey(_ event: NSEvent) -> Bool {
        guard visible, mode == .drive else { return false }
        if !event.modifierFlags.intersection([.command, .control, .option]).isEmpty { return false }
        let arrow: Teleop.Arrow? = switch event.keyCode {
        case 126: .up
        case 125: .down
        case 123: .left
        case 124: .right
        default: nil
        }
        if let arrow {
            if event.type == .keyDown {
                if !event.isARepeat { teleop.hold(arrow) }
            } else {
                teleop.release(arrow)
            }
            return true
        }
        guard event.type == .keyDown, let characters = event.charactersIgnoringModifiers, let key = Teleop.Key(character: characters) else {
            return false
        }
        teleop.press(key)
        return true
    }

    /// The window lost keyboard focus, so treat every arrow key as released.
    func releaseKeys() {
        teleop.releaseAll()
    }

    // MARK: Loops

    private func stateLoop() async {
        var failures = 0
        while !Task.isCancelled {
            let started = Date()
            let generation = self.generation
            if let client {
                do {
                    let state = try await client.state()
                    if generation == self.generation {
                        apply(state)
                        failures = 0
                        setConnected(true)
                    }
                } catch {
                    failures += 1
                    if failures >= 3 && generation == self.generation { setConnected(false) }
                }
            }
            let interval = connected && visible ? 0.05 : 0.5
            let wait = interval - Date().timeIntervalSince(started)
            if wait > 0 { try? await Task.sleep(for: .seconds(wait)) }
        }
    }

    private func infoLoop() async {
        while !Task.isCancelled {
            let generation = self.generation
            if let client, connected || info == nil, let info = try? await client.info(), generation == self.generation {
                apply(info)
            }
            try? await Task.sleep(for: .seconds(info == nil ? 1 : 5))
        }
    }

    private func commandLoop() async {
        while !Task.isCancelled {
            let started = Date()
            let name = gamepad.name
            if name != gamepadName { gamepadName = name }
            if let client, connected, visible, mode == .drive {
                if let stick = gamepad.stick() { teleop.stick(x: stick.x, y: stick.y) }
                try? await client.command(teleop.command)
            }
            let wait = Field.controlDt - Date().timeIntervalSince(started)
            if wait > 0 { try? await Task.sleep(for: .seconds(wait)) }
        }
    }

    private func startFrames(_ camera: String) {
        if feeds[camera] == nil { feeds[camera] = CameraFeed(name: camera) }
        guard frameTasks[camera] == nil else { return }
        frameTasks[camera] = Task { [weak self] in await self?.frameLoop(camera) }
    }

    private struct FrameRequest {
        var width: Int
        var height: Int
        var interval: Double
    }

    /// Fetch frames only for tiles on screen. Each new frame costs the sim thread 10 to 20 ms, so only the main camera
    /// updates at 20 fps. The other grid tiles get 5 fps, and the thumbnails under the large view get 4 fps.
    private func request(for camera: String) -> FrameRequest? {
        guard visible, connected, cameras.contains(camera) else { return nil }
        let main = camera == focused
        switch layout {
        case .grid: return FrameRequest(width: 480, height: 360, interval: main ? 0.05 : 0.2)
        case .focus: return main ? FrameRequest(width: 640, height: 480, interval: 0.05) : FrameRequest(width: 160, height: 120, interval: 0.25)
        }
    }

    private func frameLoop(_ camera: String) async {
        var frames = 0
        var windowStart = Date()
        while !Task.isCancelled {
            guard let client, let request = request(for: camera) else {
                if let feed = feeds[camera], feed.fps != 0 { feed.fps = 0 }
                frames = 0
                windowStart = Date()
                try? await Task.sleep(for: .milliseconds(100))
                continue
            }
            let started = Date()
            let generation = self.generation
            if let data = try? await client.frame(camera: camera, width: request.width, height: request.height),
               let image = await LiveModel.decode(data), generation == self.generation {
                feeds[camera]?.image = image
                frames += 1
            }
            let elapsed = Date().timeIntervalSince(windowStart)
            if elapsed >= 1 {
                feeds[camera]?.fps = Double(frames) / elapsed
                frames = 0
                windowStart = Date()
            }
            let wait = request.interval - Date().timeIntervalSince(started)
            if wait > 0 { try? await Task.sleep(for: .seconds(wait)) }
        }
    }

    /// Decode a JPEG into an image, off the main thread.
    nonisolated static func decode(_ data: Data) async -> CGImage? {
        guard let source = CGImageSourceCreateWithData(data as CFData, nil) else { return nil }
        return CGImageSourceCreateImageAtIndex(source, 0, [kCGImageSourceShouldCacheImmediately: true] as CFDictionary)
    }

    // MARK: State

    private func apply(_ state: SimState) {
        let episode = "\(state.scene)/\(state.seed)"
        if episode != lastEpisode || state.time < lastStateTime - 1e-6 {
            trail = []
            if episode != lastEpisode {
                sceneChoice = state.scene
                seedChoice = state.seed
            }
            lastEpisode = episode
        }
        if state.time > lastStateTime || trail.isEmpty {
            trail.append(state.robot.position)
            if trail.count > 240 { trail.removeFirst(trail.count - 240) }
        }
        lastStateTime = state.time
        if let speed = state.speed, speed != self.speed { self.speed = speed }
        let wasDrive = mode == .drive
        self.state = state
        if wasDrive != (mode == .drive) {
            teleop.press(.stop)
            updateActivity()
        }
    }

    private func apply(_ info: SimInfo) {
        guard info != self.info else { return }
        self.info = info
        for camera in info.cameras { startFrames(camera) }
        if !info.cameras.isEmpty, !info.cameras.contains(focused) { focused = info.cameras[0] }
        if let checkpoint, !info.checkpoints.contains(where: { Checkpoint.same($0, checkpoint) }) { self.checkpoint = nil }
        if checkpoint == nil { checkpoint = Checkpoint.latest(info.checkpoints) }
    }

    private func setConnected(_ value: Bool) {
        guard value != connected else { return }
        connected = value
        if !value {
            lastStateTime = -1
            for feed in feeds.values { feed.fps = 0 }
        }
        updateActivity()
    }

    /// While connected and on screen, stop App Nap from slowing the 20 Hz loops. If /cmd messages stop for 0.5 s, the
    /// server stops the robot.
    private func updateActivity() {
        let wanted = connected && visible
        if wanted && activity == nil {
            activity = ProcessInfo.processInfo.beginActivity(options: [.userInitiatedAllowingIdleSystemSleep], reason: "live sim")
        } else if !wanted, let activity {
            ProcessInfo.processInfo.endActivity(activity)
            self.activity = nil
        }
    }

    private func send(_ call: @escaping (SimClient) async throws -> Void, done: (() -> Void)? = nil) {
        guard let client else {
            show("no server")
            return
        }
        Task {
            do {
                try await call(client)
                done?()
            } catch {
                show(error.localizedDescription)
            }
        }
    }

    private func show(_ message: String) {
        error = message
        errorTask?.cancel()
        errorTask = Task { [weak self] in
            try? await Task.sleep(for: .seconds(4))
            if !Task.isCancelled { self?.error = nil }
        }
    }
}

/// The first connected game controller with sticks. It still receives input while another window is in front, so you
/// can drive without switching back to the app.
@MainActor
final class Gamepad {
    init() {
        GCController.shouldMonitorBackgroundEvents = true
    }

    private var controller: GCController? {
        GCController.current?.extendedGamepad != nil ? GCController.current : GCController.controllers().first { $0.extendedGamepad != nil }
    }

    var name: String? { controller.map { $0.vendorName ?? "Gamepad" } }

    /// The left stick position, with x to the right and y up.
    func stick() -> (x: Double, y: Double)? {
        guard let pad = controller?.extendedGamepad else { return nil }
        return (Double(pad.leftThumbstick.xAxis.value), Double(pad.leftThumbstick.yAxis.value))
    }
}
