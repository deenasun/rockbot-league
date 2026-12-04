import Foundation

/// The contents of a raw episode's meta.json.
public struct EpisodeMeta: Hashable, Sendable {
    public var scene: String?
    public var seed: Int?
    public var collection: String?
    public var planner: String?
    public var success: Bool?
    public var scoreTime: Double?
    public var duration: Double?
    public var fps: Double?
    public var cameras: [String]
    public var videoSize: [Int]
    public var side: String?
    public var created: String?

    public init(scene: String? = nil, seed: Int? = nil, collection: String? = nil, planner: String? = nil, success: Bool? = nil,
                scoreTime: Double? = nil, duration: Double? = nil, fps: Double? = nil, cameras: [String] = [],
                videoSize: [Int] = [], side: String? = nil, created: String? = nil) {
        self.scene = scene
        self.seed = seed
        self.collection = collection
        self.planner = planner
        self.success = success
        self.scoreTime = scoreTime
        self.duration = duration
        self.fps = fps
        self.cameras = cameras
        self.videoSize = videoSize
        self.side = side
        self.created = created
    }

    public init(json data: Data) {
        let object = JSON.object(data) ?? [:]
        self.init(scene: JSON.string(object["scene"]), seed: JSON.int(object["seed"]), collection: JSON.string(object["collection"]),
                  planner: JSON.string(object["planner"]), success: JSON.bool(object["success"]),
                  scoreTime: JSON.double(object["score_time"]), duration: JSON.double(object["duration"]),
                  fps: JSON.double(object["fps"]), cameras: JSON.strings(object["cameras"]),
                  videoSize: (JSON.doubles(object["video_size"]) ?? []).filter(\.isFinite).map { Int($0) },
                  side: JSON.string(object["side"]), created: JSON.string(object["created"]))
    }

    public var rows: [InfoRow] {
        var rows: [InfoRow] = []
        func add(_ label: String, _ value: String?) {
            if let value, !value.isEmpty { rows.append(InfoRow(label: label, value: value)) }
        }
        add("scene", scene)
        add("seed", seed.map(String.init))
        add("collection", collection)
        add("planner", planner)
        add("success", success.map { $0 ? "yes" : "no" })
        add("score time", scoreTime.map { String(format: "%.2f s", $0) })
        add("duration", duration.map { String(format: "%.2f s", $0) })
        add("side", side)
        add("video", videoSize.count == 2 ? "\(videoSize[0])×\(videoSize[1]) @ \(fps.map { JSON.format($0) } ?? "?") fps" : nil)
        add("created", created.map { $0.replacingOccurrences(of: "T", with: " ") })
        return rows
    }
}

public struct CameraVideo: Hashable, Sendable {
    public var camera: String
    public var url: URL

    public init(camera: String, url: URL) {
        self.camera = camera
        self.url = url
    }
}

/// data/raw/<collection>/<scene>/episode_*/
public struct Episode: Identifiable, Hashable, Sendable {
    public var collection: String
    public var scene: String
    public var name: String
    public var folder: URL
    public var meta: EpisodeMeta
    public var videos: [CameraVideo]

    public init(collection: String, scene: String, name: String, folder: URL, meta: EpisodeMeta, videos: [CameraVideo]) {
        self.collection = collection
        self.scene = scene
        self.name = name
        self.folder = folder
        self.meta = meta
        self.videos = videos
    }

    public var id: String { "\(collection)/\(scene)/\(name)" }

    /// "episode_0007" -> "0007".
    public var number: String { name.hasPrefix("episode_") ? String(name.dropFirst("episode_".count)) : name }

    public var trajectoryURL: URL { folder.appendingPathComponent("trajectory.json") }
}

public struct EpisodeGroup: Identifiable, Hashable, Sendable {
    public var collection: String
    public var scene: String
    public var episodes: [Episode]

    public var id: String { "\(collection)/\(scene)" }
}

public enum EpisodeLibrary {
    public static let cameraOrder = ["overhead", "onboard", "chase", "broadcast"]

    /// Find every <root>/data/raw/<collection>/<scene>/episode_*/ folder that has a meta.json.
    public static func scan(root: URL) -> [Episode] {
        var episodes: [Episode] = []
        for collection in Workspace.folders(in: Workspace.raw(root)) {
            for scene in Workspace.folders(in: collection) {
                for folder in Workspace.folders(in: scene) where folder.lastPathComponent.hasPrefix("episode_") {
                    guard let data = try? Data(contentsOf: folder.appendingPathComponent("meta.json")) else { continue }
                    let meta = EpisodeMeta(json: data)
                    episodes.append(Episode(collection: collection.lastPathComponent, scene: scene.lastPathComponent,
                                            name: folder.lastPathComponent, folder: folder, meta: meta,
                                            videos: videos(in: folder, cameras: meta.cameras)))
                }
            }
        }
        return episodes
    }

    /// Group episodes by collection, then by scene, in folder order.
    public static func groups(_ episodes: [Episode]) -> [EpisodeGroup] {
        var groups: [EpisodeGroup] = []
        for episode in episodes {
            if let last = groups.indices.last, groups[last].collection == episode.collection, groups[last].scene == episode.scene {
                groups[last].episodes.append(episode)
            } else {
                groups.append(EpisodeGroup(collection: episode.collection, scene: episode.scene, episodes: [episode]))
            }
        }
        return groups
    }

    /// The camera videos in the folder. They are sorted in meta.json's order first, then the usual camera order, then by name.
    static func videos(in folder: URL, cameras: [String]) -> [CameraVideo] {
        let files = (try? FileManager.default.contentsOfDirectory(atPath: folder.path)) ?? []
        let available = files.filter { $0.hasSuffix(".mp4") }.map { String($0.dropLast(4)) }
        var ordered: [String] = []
        for camera in cameras + cameraOrder + available.sorted() where available.contains(camera) && !ordered.contains(camera) {
            ordered.append(camera)
        }
        return ordered.map { CameraVideo(camera: $0, url: folder.appendingPathComponent("\($0).mp4")) }
    }
}

/// The contents of trajectory.json: rows of robot, ball, defender and command at 10 Hz.
public struct Trajectory: Hashable, Sendable {
    public var time: [Double]
    public var robot: [Pose]
    public var ball: [Position]
    public var defender: [Pose?]
    public var command: [Twist]

    public init(time: [Double], robot: [Pose], ball: [Position], defender: [Pose?], command: [Twist]) {
        self.time = time
        self.robot = robot
        self.ball = ball
        self.defender = defender
        self.command = command
    }

    public static let empty = Trajectory(time: [], robot: [], ball: [], defender: [], command: [])

    public var count: Int { robot.count }
    public var duration: Double { time.last ?? 0 }
    public var hasDefender: Bool { defender.contains { $0 != nil } }

    /// Reads either columns ({"time": [...], "robot": [[x, y, th], ...], ...}) or a list of row objects. Rows with no
    /// robot pose are dropped, and a missing time column means 10 Hz. Times are counted from the first row, because video
    /// frame 0 is row 0, and a recording started partway through a run carries the sim's clock.
    public init?(json data: Data) {
        guard let parsed = JSON.parse(data) else { return nil }
        var columns: [String: Any]
        if let object = parsed as? [String: Any] {
            columns = object
            if let rows = object["rows"] as? [[String: Any]] { columns = Trajectory.columns(rows) }
        } else if let rows = parsed as? [[String: Any]] {
            columns = Trajectory.columns(rows)
        } else {
            return nil
        }
        guard let robotRows = JSON.rows(columns["robot"]) else { return nil }
        let times = JSON.doubles(columns["time"]) ?? []
        let ballRows = JSON.rows(columns["ball"]) ?? []
        let defenderRows = JSON.rows(columns["defender"]) ?? []
        let commandRows = JSON.rows(columns["command"]) ?? []
        var trajectory = Trajectory.empty
        for (index, row) in robotRows.enumerated() {
            guard let pose = Pose(row) else { continue }
            let time = index < times.count && times[index].isFinite ? times[index] : Double(index) * 0.1
            let ball = index < ballRows.count ? Position(ballRows[index]) : nil
            trajectory.time.append(time)
            trajectory.robot.append(pose)
            trajectory.ball.append(ball ?? trajectory.ball.last ?? Position(x: 0, y: 0))
            trajectory.defender.append(index < defenderRows.count ? Pose(defenderRows[index]) : nil)
            var command = Twist.zero
            if index < commandRows.count, let row = commandRows[index], row.count >= 2, row[0].isFinite, row[1].isFinite {
                command = Twist(linear: row[0], angular: row[1])
            }
            trajectory.command.append(command)
        }
        if let start = trajectory.time.first, start != 0 {
            trajectory.time = trajectory.time.map { $0 - start }
        }
        self = trajectory
    }

    static func columns(_ rows: [[String: Any]]) -> [String: Any] {
        var columns: [String: Any] = [:]
        for key in ["time", "robot", "ball", "defender", "command"] {
            columns[key] = rows.map { $0[key] ?? NSNull() }
        }
        return columns
    }

    public struct Sample: Hashable, Sendable {
        public var time: Double
        public var robot: Pose
        public var ball: Position
        public var defender: Pose?
        public var command: Twist
    }

    /// The state at time t, blended between the rows just before and after it.
    public func sample(at t: Double) -> Sample? {
        guard !robot.isEmpty else { return nil }
        if t <= time[0] || robot.count == 1 {
            return Sample(time: time[0], robot: robot[0], ball: ball[0], defender: defender[0], command: command[0])
        }
        let last = robot.count - 1
        if t >= time[last] {
            return Sample(time: time[last], robot: robot[last], ball: ball[last], defender: defender[last], command: command[last])
        }
        var low = 0
        var high = last
        while high - low > 1 {
            let middle = (low + high) / 2
            if time[middle] <= t { low = middle } else { high = middle }
        }
        let span = time[high] - time[low]
        let fraction = span > 0 ? (t - time[low]) / span : 0
        func mix(_ a: Double, _ b: Double) -> Double { a + (b - a) * fraction }
        let start = robot[low]
        let end = robot[high]
        let pose = Pose(x: mix(start.x, end.x), y: mix(start.y, end.y), theta: start.theta + wrapAngle(end.theta - start.theta) * fraction)
        let ballPosition = Position(x: mix(ball[low].x, ball[high].x), y: mix(ball[low].y, ball[high].y))
        var defenderPose: Pose? = defender[low]
        if let a = defender[low], let b = defender[high] {
            defenderPose = Pose(x: mix(a.x, b.x), y: mix(a.y, b.y), theta: a.theta + wrapAngle(b.theta - a.theta) * fraction)
        }
        return Sample(time: t, robot: pose, ball: ballPosition, defender: defenderPose, command: fraction < 0.5 ? command[low] : command[high])
    }
}
