import Foundation
import Testing
@testable import RockbotKit

@Test func stateReadsEveryField() throws {
    let json = """
    {"time": 7.35, "scene": "defender", "seed": 3, "mode": "policy", "paused": false, "recording": true, "scored": false,
     "robot": [0.1, -0.2, 1.57], "robot_velocity": [0.2, -0.5], "ball": [0.3, 0.05], "ball_velocity": [0.01, 0.0],
     "defender": [0.7, 0.0, 3.14], "command": [0.18, 0.4],
     "plan": [[0.1, 0.0, 0.0], [0.2, 0.0, 0.0], [0.3, 0.0, 0.0], [0.4, 0.0, 0.0], [0.5, 0.0, 0.0], [0.6, 0.0, 0.0], [0.7, 0.0, 0.0], [0.8, 0.0, 0.0]],
     "samples": [[[0.1, 0.1, 0.0], [0.2, 0.1, 0.0]], [[0.1, -0.1, 0.0], [0.2, -0.1, 0.0]]],
     "field": {"length": 2.0, "width": 1.5, "goal_width": 0.4}}
    """
    let state = try #require(SimState(json: Data(json.utf8)))
    #expect(state.time == 7.35)
    #expect(state.scene == "defender")
    #expect(state.seed == 3)
    #expect(state.mode == "policy")
    #expect(state.recording)
    #expect(state.robot == Pose(x: 0.1, y: -0.2, theta: 1.57))
    #expect(state.robotVelocity == Twist(linear: 0.2, angular: -0.5))
    #expect(state.ball == Position(x: 0.3, y: 0.05))
    #expect(state.defender == Pose(x: 0.7, y: 0.0, theta: 3.14))
    #expect(state.command == Twist(linear: 0.18, angular: 0.4))
    #expect(state.plan.count == 8)
    #expect(state.samples.count == 2)
    #expect(state.field == .standard)
}

@Test func stateToleratesNullsAndNaN() throws {
    // Python's json module writes numpy's NaN as a bare NaN, which isn't standard JSON.
    let json = """
    {"time": 1, "scene": "kickoff", "seed": 0, "mode": "drive", "paused": true, "recording": false, "scored": true,
     "robot": [0, 0, 0], "robot_velocity": [0, 0], "ball": [1.02, 0.0], "ball_velocity": [0, 0],
     "defender": [NaN, NaN, NaN], "command": [0, 0], "plan": null, "samples": null}
    """
    let state = try #require(SimState(json: Data(json.utf8)))
    #expect(state.defender == nil)
    #expect(state.plan.isEmpty)
    #expect(state.samples.isEmpty)
    #expect(state.paused)
    #expect(state.scored)
    #expect(state.field == .standard)
}

@Test func infoFillsDefaults() throws {
    let info = try #require(SimInfo(json: Data(#"{"scenes": ["kickoff"], "cameras": ["overhead", "chase"]}"#.utf8)))
    #expect(info.scenes == ["kickoff"])
    #expect(info.cameras == ["overhead", "chase"])
    #expect(info.modes == ["drive", "autopilot", "policy"])
    #expect(info.checkpoints.isEmpty)
    #expect(info.controlDt == 0.05)
}

@Test func serverTextBecomesBaseURL() {
    #expect(SimClient.url(from: "127.0.0.1:8765")?.absoluteString == "http://127.0.0.1:8765")
    #expect(SimClient.url(from: " http://127.0.0.1:8765/ ")?.absoluteString == "http://127.0.0.1:8765")
    #expect(SimClient.url(from: "") == nil)
    #expect(SimClient.url(from: "ftp://host") == nil)
}

@Test func stateReportsTheRunningCheckpoint() throws {
    let policy = try #require(SimState(json: Data(#"{"mode": "policy", "checkpoint": "runs/flow-v1/checkpoints/step_020000.pt"}"#.utf8)))
    #expect(policy.checkpoint == "runs/flow-v1/checkpoints/step_020000.pt")
    let drive = try #require(SimState(json: Data(#"{"mode": "drive", "checkpoint": null}"#.utf8)))
    #expect(drive.checkpoint == nil)
}

@Test func checkpointPathsMatchAcrossRoots() {
    let absolute = "/Users/example/Documents/rockbot-league/runs/flow-v1/checkpoints/step_020000.pt"
    #expect(Checkpoint.same(absolute, "runs/flow-v1/checkpoints/step_020000.pt"))
    #expect(Checkpoint.same("runs/flow-v1/checkpoints/step_020000.pt", absolute))
    #expect(!Checkpoint.same(absolute, "runs/flow-v1/checkpoints/step_002000.pt"))
    #expect(!Checkpoint.same(absolute, "w-v1/checkpoints/step_020000.pt"))
}

@Test func defaultCheckpointIsTheFirstRunsNewest() {
    let paths = ["/r/runs/flow-v1/checkpoints/step_002000.pt", "/r/runs/flow-v1/checkpoints/step_020000.pt",
                 "/r/runs/flow-v1/checkpoints/step_004000.pt", "/r/runs/mse-v1/checkpoints/step_040000.pt"]
    #expect(Checkpoint.latest(paths) == "/r/runs/flow-v1/checkpoints/step_020000.pt")
    #expect(Checkpoint.latest([]) == nil)
}

@Test func checkpointLabelsNameTheRunAndStep() {
    #expect(Checkpoint.label("runs/flow-v1/checkpoints/step_020000.pt") == "flow-v1 · step_020000")
    #expect(Checkpoint.label("/abs/runs/mse-v1/checkpoints/step_000500.pt") == "mse-v1 · step_000500")
    #expect(Checkpoint.label("model.pt") == "model")
}

@Test func goalLineMatchesFieldPy() {
    #expect(goalScored(Position(x: 1.01, y: 0.1)))
    #expect(!goalScored(Position(x: 1.01, y: 0.25)))
    #expect(!goalScored(Position(x: 0.99, y: 0.0)))
}
