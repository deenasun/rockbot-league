import Foundation

/// Made-up data for screenshots and tests, so nothing depends on a real recording or run.
public enum Sample {
    public static let info = SimInfo(scenes: ["kickoff", "facing_away", "wrong_side", "defender", "corner"],
                                     cameras: ["overhead", "onboard", "chase", "broadcast"],
                                     checkpoints: ["runs/flow-v1/checkpoints/step_020000.pt", "runs/flow-v1/checkpoints/step_010000.pt",
                                                   "runs/mse-v1/checkpoints/step_020000.pt"])

    public struct Start: Hashable, Sendable {
        public var robot: Pose
        public var ball: Position
        public var defender: Pose?
    }

    public static let starts: [String: Start] = [
        "kickoff": Start(robot: Pose(x: -0.62, y: 0.05, theta: 0.1), ball: Position(x: 0.0, y: 0.0)),
        "wrong_side": Start(robot: Pose(x: 0.45, y: 0.08, theta: .pi), ball: Position(x: 0.0, y: 0.1)),
        "defender": Start(robot: Pose(x: -0.55, y: 0.35, theta: -0.4), ball: Position(x: 0.15, y: -0.12),
                          defender: Pose(x: 0.72, y: 0.02, theta: .pi)),
        "corner": Start(robot: Pose(x: -0.3, y: 0.25, theta: -0.6), ball: Position(x: 0.55, y: -0.6)),
    ]

    public static let trajectory = rollout(starts["defender"]!)

    /// The live state partway through the sample push, in policy mode, with the plan and the sampled plans.
    public static var state: SimState { state(at: 3.4) }

    public static func state(at time: Double, mode: String = "policy") -> SimState {
        let trajectory = Sample.trajectory
        let now = trajectory.sample(at: time)!
        let plan = (1...Field.chunkSize).map { trajectory.sample(at: time + Double($0) * Field.waypointDt)!.robot }
        var samples: [[Pose]] = []
        for chunk in 0..<10 {
            let bend = noise(Double(chunk), 1) * 0.012
            let stretch = 1 + noise(Double(chunk), 2) * 0.12
            let mirrored = chunk >= 8
            samples.append(plan.enumerated().map { index, pose in
                let k = Double(index + 1)
                var lateral = bend * k
                if mirrored { lateral = -0.045 * k * (1 - Double(index) / 9) }
                let along = (stretch - 1) * 0.03 * k
                return Pose(x: pose.x + cos(pose.theta) * along - sin(pose.theta) * lateral,
                            y: pose.y + sin(pose.theta) * along + cos(pose.theta) * lateral, theta: pose.theta)
            })
        }
        return SimState(time: time, scene: "defender", seed: 3, mode: mode, robot: now.robot,
                        robotVelocity: now.command, ball: now.ball, defender: now.defender, command: now.command,
                        plan: plan, samples: mode == "policy" ? samples : [],
                        checkpoint: mode == "policy" ? "runs/flow-v1/checkpoints/step_020000.pt" : nil)
    }

    public static func rollout(_ start: Start, skill: Double = 1, side: Double = 1) -> Trajectory {
        rollout(start: start.robot, ball: start.ball, defender: start.defender, skill: skill, side: side)
    }

    /// A made-up push at 10 Hz: the robot curves around behind the ball, then drives it toward the goal. With skill below
    /// 1, it wobbles on the way and aims toward one side of the goal opening.
    public static func rollout(start: Pose, ball: Position, defender: Pose? = nil, skill: Double = 1, side: Double = 1) -> Trajectory {
        let dt = 0.1
        let contact = Field.robotRadius + Field.ballRadius
        let aim = Position(x: Field.length / 2 + 0.1, y: (1 - skill) * 0.55 * side)
        var directionX = aim.x - ball.x
        var directionY = aim.y - ball.y
        let norm = (directionX * directionX + directionY * directionY).squareRoot()
        directionX /= norm
        directionY /= norm
        let approach = Position(x: ball.x - directionX * (contact + 0.08), y: ball.y - directionY * (contact + 0.08))

        // Approach on a smooth curve (a cubic Bezier) that starts along the robot's heading and ends along the push direction.
        let p0 = start.position
        let p1 = Position(x: p0.x + cos(start.theta) * 0.4, y: p0.y + sin(start.theta) * 0.4)
        let p2 = Position(x: approach.x - directionX * 0.4, y: approach.y - directionY * 0.4)
        let p3 = approach
        func bezier(_ s: Double) -> Position {
            let a = (1 - s) * (1 - s) * (1 - s)
            let b = 3 * (1 - s) * (1 - s) * s
            let c = 3 * (1 - s) * s * s
            let d = s * s * s
            return Position(x: a * p0.x + b * p1.x + c * p2.x + d * p3.x, y: a * p0.y + b * p1.y + c * p2.y + d * p3.y)
        }
        var length = 0.0
        var previous = p0
        for index in 1...50 {
            let point = bezier(Double(index) / 50)
            length += hypot(point.x - previous.x, point.y - previous.y)
            previous = point
        }
        var robotPath: [Position] = []
        var ballPath: [Position] = []
        let count = max(2, Int(length / 0.17 / dt))
        for index in 0...count {
            let s = Double(index) / Double(count)
            var point = bezier(s)
            let wobble = sin(.pi * s * 3) * (1 - skill) * 0.1 * side
            point.x += -directionY * wobble * sin(.pi * s)
            point.y += directionX * wobble * sin(.pi * s)
            robotPath.append(point)
            ballPath.append(ball)
        }

        // Push straight along the aim line. Once they touch, the ball rides on the front of the robot.
        var robot = approach
        var ballNow = ball
        for _ in 0..<200 {
            robot.x += directionX * 0.2 * dt
            robot.y += directionY * 0.2 * dt
            if hypot(ballNow.x - robot.x, ballNow.y - robot.y) < contact {
                ballNow = Position(x: robot.x + directionX * contact, y: robot.y + directionY * contact)
            }
            robotPath.append(robot)
            ballPath.append(ballNow)
            if ballNow.x > Field.length / 2 + Field.ballRadius { break }
            if abs(ballNow.y) > Field.width / 2 - Field.ballRadius { break }
            if ballNow.x > Field.length / 2 - Field.ballRadius && abs(ballNow.y) > Field.goalWidth / 2 { break }
        }
        for _ in 0..<20 {
            robotPath.append(robotPath.last!)
            ballPath.append(ballPath.last!)
        }

        var trajectory = Trajectory.empty
        var theta = start.theta
        for index in robotPath.indices {
            let next = robotPath[min(index + 1, robotPath.count - 1)]
            let here = robotPath[index]
            let distance = hypot(next.x - here.x, next.y - here.y)
            let heading = distance > 1e-6 ? atan2(next.y - here.y, next.x - here.x) : theta
            let turn = wrapAngle(heading - theta)
            theta = index == 0 ? start.theta : theta + turn
            trajectory.time.append(Double(index) * dt)
            trajectory.robot.append(Pose(x: here.x, y: here.y, theta: wrapAngle(theta)))
            trajectory.ball.append(ballPath[index])
            trajectory.defender.append(defender)
            trajectory.command.append(Twist(linear: distance / dt, angular: turn / dt))
        }
        return trajectory
    }

    public static func scoreTime(_ trajectory: Trajectory) -> Double? {
        trajectory.ball.firstIndex { goalScored($0) }.map { trajectory.time[$0] }
    }

    // MARK: Replay

    public static let episodes: [Episode] = {
        let rows: [(String, String, Int, Bool, Double)] = [
            ("scripted", "defender", 3, true, 11.6), ("scripted", "defender", 4, true, 13.2), ("scripted", "defender", 5, false, 60.0),
            ("scripted", "wrong_side", 0, true, 15.4), ("scripted", "wrong_side", 1, true, 14.1),
            ("teleop", "kickoff", 0, true, 9.8), ("teleop", "kickoff", 1, true, 12.1), ("teleop", "kickoff", 2, false, 60.0),
            ("teleop", "corner", 0, true, 18.7),
        ]
        return rows.map { collection, scene, seed, success, duration in
            let name = String(format: "episode_%04d", seed)
            let folder = URL(fileURLWithPath: "/Users/example/Documents/rockbot-league/data/raw/\(collection)/\(scene)/\(name)")
            let meta = EpisodeMeta(scene: scene, seed: seed, collection: collection, planner: collection == "teleop" ? "human" : "scripted",
                                   success: success, scoreTime: success ? duration - 2 : nil, duration: duration, fps: 20,
                                   cameras: info.cameras, videoSize: [320, 240], side: scene == "wrong_side" ? "left" : nil,
                                   created: "2026-12-03T14:20:0\(seed)")
            return Episode(collection: collection, scene: scene, name: name, folder: folder, meta: meta,
                           videos: info.cameras.map { CameraVideo(camera: $0, url: folder.appendingPathComponent("\($0).mp4")) })
        }
    }()

    // MARK: Runs

    public static let runs: [RunInfo] = [
        RunInfo(name: "flow-v2", folder: URL(fileURLWithPath: "/Users/example/Documents/rockbot-league/runs/flow-v2"), status: "running",
                lastStep: 6400, modified: Date(timeIntervalSince1970: 1_796_342_400)),
        RunInfo(name: "flow-v1", folder: URL(fileURLWithPath: "/Users/example/Documents/rockbot-league/runs/flow-v1"), status: "finished",
                lastStep: 20000, modified: Date(timeIntervalSince1970: 1_796_330_000)),
        RunInfo(name: "mse-v1", folder: URL(fileURLWithPath: "/Users/example/Documents/rockbot-league/runs/mse-v1"), status: "finished",
                lastStep: 20000, modified: Date(timeIntervalSince1970: 1_796_320_000)),
        RunInfo(name: "collect-teleop", folder: URL(fileURLWithPath: "/Users/example/Documents/rockbot-league/runs/collect-teleop"),
                status: "finished", lastStep: 42, modified: Date(timeIntervalSince1970: 1_796_310_000)),
    ]

    public static let mediaKeys = ["eval/kickoff", "eval/wrong_side", "eval/defender", "eval/corner"]
    public static let mediaSteps = [2000, 4000, 6000, 8000, 10000, 12000]

    public static func runData(_ name: String) -> RunData {
        let flow = name.hasPrefix("flow")
        let last = name == "flow-v2" ? 6400 : (name.hasPrefix("collect") ? 42 : 20000)
        var metrics: [String: [MetricPoint]] = [:]
        if name.hasPrefix("collect") {
            for episode in 0...last {
                let step = Double(episode)
                metrics["collect/success", default: []].append(MetricPoint(step: step, value: noise(step, 4) > -0.6 ? 1 : 0))
                metrics["collect/duration", default: []].append(MetricPoint(step: step, value: 13 + noise(step, 5) * 4))
            }
        } else {
            for step in stride(from: 0, through: last, by: 50) {
                let s = Double(step)
                let loss = flow ? 1.05 * exp(-s / 2600) + 0.13 + noise(s, 1) * 0.035 : 0.55 * exp(-s / 2100) + 0.035 + noise(s, 1) * 0.008
                metrics["train/loss", default: []].append(MetricPoint(step: s, value: loss))
                let warm = min(1, s / 500)
                metrics["train/lr", default: []].append(MetricPoint(step: s, value: 1e-3 * warm * 0.5 * (1 + cos(.pi * s / 20000))))
                metrics["train/grad_norm", default: []].append(MetricPoint(step: s, value: 2.4 * exp(-s / 5000) + 0.4 + abs(noise(s, 2)) * 0.3))
                metrics["perf/steps_per_second", default: []].append(MetricPoint(step: s, value: (flow ? 182 : 240) + noise(s, 3) * 9))
            }
            for step in stride(from: 2000, through: last, by: 2000) {
                let s = Double(step)
                let reach = 1 - exp(-s / 6000)
                metrics["eval/success_rate", default: []].append(MetricPoint(step: s, value: (flow ? 0.15 + 0.72 * reach : 0.1 + 0.46 * reach) + noise(s, 6) * 0.03))
                metrics["eval/wrong_side_success", default: []].append(MetricPoint(step: s, value: flow ? 0.05 + 0.78 * reach : 0.05 + 0.22 * reach))
                metrics["eval/ade", default: []].append(MetricPoint(step: s, value: (flow ? 0.06 : 0.08) + 0.2 * exp(-s / 5000)))
                metrics["eval/fde", default: []].append(MetricPoint(step: s, value: (flow ? 0.11 : 0.16) + 0.35 * exp(-s / 5000)))
            }
        }
        var media: [MediaEntry] = []
        if flow {
            for step in mediaSteps where step <= last {
                for key in mediaKeys {
                    let file = key.replacingOccurrences(of: "/", with: "_") + String(format: "_%06d.mp4", step)
                    var entry = MediaEntry(step: step, key: key, kind: .video,
                                           url: URL(fileURLWithPath: "/Users/example/Documents/rockbot-league/runs/\(name)/media/\(file)"))
                    entry.caption = scoreTime(rollout(for: entry)).map { String(format: "scored in %.1f s", $0) } ?? "missed (60 s)"
                    media.append(entry)
                }
            }
        }
        var summary = [InfoRow(label: "status", value: name == "flow-v2" ? "running" : "finished"),
                       InfoRow(label: "last_step", value: String(last))]
        for key in metrics.keys.sorted() {
            summary.append(InfoRow(label: key, value: Format.number(metrics[key]!.last!.value)))
        }
        let config = name.hasPrefix("collect")
            ? [InfoRow(label: "collection", value: "teleop"), InfoRow(label: "episodes", value: "42"), InfoRow(label: "scenes", value: "[kickoff, wrong_side, defender, corner]")]
            : [InfoRow(label: "data.dataset", value: "data/dataset/teleop-v1.zarr"), InfoRow(label: "data.mirror", value: "true"),
               InfoRow(label: "model.hidden", value: "256"), InfoRow(label: "model.layers", value: "4"),
               InfoRow(label: "objective", value: flow ? "flow" : "mse"), InfoRow(label: "sampling.euler_steps", value: flow ? "10" : "1"),
               InfoRow(label: "train.batch_size", value: "256"), InfoRow(label: "train.lr", value: "0.001"),
               InfoRow(label: "train.steps", value: "20000")]
        return RunData(name: name, metrics: metrics, media: media, summary: summary, config: config)
    }

    /// The episode that a sample media entry shows. Later training steps push the ball more cleanly into the goal.
    public static func rollout(for entry: MediaEntry) -> Trajectory {
        let scene = Metrics.shortName(entry.key)
        let start = starts[scene] ?? starts["kickoff"]!
        let offsets: [String: Double] = ["kickoff": 0.25, "wrong_side": -0.1, "defender": 0.05, "corner": 0.0]
        let offset = offsets[scene] ?? 0
        let skill = min(1, max(0, Double(entry.step) / 10000 + offset))
        return rollout(start, skill: skill, side: noise(Double(entry.step), 7) > 0 ? 1 : -1)
    }

    /// A pseudo-random number in -1...1 that is the same every time the app runs.
    public static func noise(_ a: Double, _ b: Double = 0) -> Double {
        let value = sin(a * 12.9898 + b * 78.233) * 43758.5453
        return (value - value.rounded(.down)) * 2 - 1
    }
}
