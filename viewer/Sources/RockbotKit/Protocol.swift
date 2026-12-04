import Foundation

/// GET /info.
public struct SimInfo: Hashable, Sendable {
    public var scenes: [String]
    public var cameras: [String]
    public var modes: [String]
    public var checkpoints: [String]
    public var controlDt: Double

    public init(scenes: [String] = [], cameras: [String] = [], modes: [String] = ["drive", "autopilot", "policy"],
                checkpoints: [String] = [], controlDt: Double = Field.controlDt) {
        self.scenes = scenes
        self.cameras = cameras
        self.modes = modes
        self.checkpoints = checkpoints
        self.controlDt = controlDt
    }

    public init?(json data: Data) {
        guard let object = JSON.object(data) else { return nil }
        scenes = JSON.strings(object["scenes"])
        cameras = JSON.strings(object["cameras"])
        let modes = JSON.strings(object["modes"])
        self.modes = modes.isEmpty ? ["drive", "autopilot", "policy"] : modes
        checkpoints = JSON.strings(object["checkpoints"])
        controlDt = JSON.double(object["control_dt"]) ?? Field.controlDt
    }
}

/// GET /state.
public struct SimState: Hashable, Sendable {
    public var time: Double
    public var scene: String
    public var seed: Int
    public var mode: String
    public var paused: Bool
    public var recording: Bool
    public var scored: Bool
    public var robot: Pose
    public var robotVelocity: Twist
    public var ball: Position
    public var ballVelocity: Position
    public var defender: Pose?
    public var command: Twist
    public var plan: [Pose]
    public var samples: [[Pose]]
    public var field: FieldSize
    /// How many times faster than real time the sim runs.
    public var speed: Double?
    /// In policy mode, the checkpoint file the policy is running. A relative path starts at the repo root.
    public var checkpoint: String?

    public init(time: Double = 0, scene: String = "", seed: Int = 0, mode: String = "drive", paused: Bool = false,
                recording: Bool = false, scored: Bool = false, robot: Pose = Pose(x: 0, y: 0, theta: 0),
                robotVelocity: Twist = .zero, ball: Position = Position(x: 0, y: 0), ballVelocity: Position = Position(x: 0, y: 0),
                defender: Pose? = nil, command: Twist = .zero, plan: [Pose] = [], samples: [[Pose]] = [],
                field: FieldSize = .standard, speed: Double? = nil, checkpoint: String? = nil) {
        self.time = time
        self.scene = scene
        self.seed = seed
        self.mode = mode
        self.paused = paused
        self.recording = recording
        self.scored = scored
        self.robot = robot
        self.robotVelocity = robotVelocity
        self.ball = ball
        self.ballVelocity = ballVelocity
        self.defender = defender
        self.command = command
        self.plan = plan
        self.samples = samples
        self.field = field
        self.speed = speed
        self.checkpoint = checkpoint
    }

    public init?(json data: Data) {
        guard let object = JSON.object(data) else { return nil }
        self.init()
        time = JSON.double(object["time"]) ?? 0
        scene = JSON.string(object["scene"]) ?? ""
        seed = JSON.int(object["seed"]) ?? 0
        mode = JSON.string(object["mode"]) ?? "drive"
        paused = JSON.bool(object["paused"]) ?? false
        recording = JSON.bool(object["recording"]) ?? false
        scored = JSON.bool(object["scored"]) ?? false
        robot = Pose(JSON.doubles(object["robot"])) ?? robot
        if let velocity = JSON.doubles(object["robot_velocity"]), velocity.count >= 2 {
            robotVelocity = Twist(linear: velocity[0], angular: velocity[1])
        }
        ball = Position(JSON.doubles(object["ball"])) ?? ball
        ballVelocity = Position(JSON.doubles(object["ball_velocity"])) ?? ballVelocity
        defender = Pose(JSON.doubles(object["defender"]))
        if let command = JSON.doubles(object["command"]), command.count >= 2 {
            self.command = Twist(linear: command[0], angular: command[1])
        }
        plan = SimState.poses(object["plan"])
        samples = (object["samples"] as? [Any])?.map { SimState.poses($0) }.filter { !$0.isEmpty } ?? []
        if let field = object["field"] as? [String: Any] {
            self.field = FieldSize(length: JSON.double(field["length"]) ?? Field.length,
                                   width: JSON.double(field["width"]) ?? Field.width,
                                   goalWidth: JSON.double(field["goal_width"]) ?? Field.goalWidth)
        }
        speed = JSON.double(object["speed"])
        checkpoint = JSON.string(object["checkpoint"]).flatMap { $0.isEmpty ? nil : $0 }
    }

    static func poses(_ value: Any?) -> [Pose] {
        (JSON.rows(value) ?? []).compactMap { Pose($0) }
    }
}

public enum SimMode: String, CaseIterable, Sendable {
    case drive, autopilot, policy

    public var label: String {
        switch self {
        case .drive: return "Drive"
        case .autopilot: return "Autopilot"
        case .policy: return "Policy"
        }
    }
}

public enum Checkpoint {
    /// Whether two paths point to the same file, when one is relative and the other is absolute
    /// ("runs/flow-v1/checkpoints/step_020000.pt" and "/Users/.../rockbot-league/runs/flow-v1/checkpoints/step_020000.pt").
    public static func same(_ first: String, _ second: String) -> Bool {
        first == second || first.hasSuffix("/" + second) || second.hasSuffix("/" + first)
    }

    /// The newest checkpoint of the first run listed. It is the default until the server reports which one it is running.
    public static func latest(_ paths: [String]) -> String? {
        guard let first = paths.first else { return nil }
        let run = folder(first)
        return paths.filter { folder($0) == run }.max { name($0).localizedStandardCompare(name($1)) == .orderedAscending }
    }

    static func folder(_ path: String) -> String {
        (path as NSString).deletingLastPathComponent
    }

    static func name(_ path: String) -> String {
        (path as NSString).lastPathComponent
    }

    /// "runs/flow-v1/checkpoints/step_020000.pt" -> "flow-v1 · step_020000".
    public static func label(_ path: String) -> String {
        let parts = path.split(separator: "/").map(String.init)
        let file = (parts.last ?? path).replacingOccurrences(of: ".pt", with: "").replacingOccurrences(of: ".pth", with: "")
        if let index = parts.firstIndex(of: "checkpoints"), index > 0 { return "\(parts[index - 1]) · \(file)" }
        if parts.count >= 2 { return "\(parts[parts.count - 2]) · \(file)" }
        return file
    }
}
