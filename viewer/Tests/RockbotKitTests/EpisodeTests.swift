import Foundation
import Testing
@testable import RockbotKit

private func scratch() -> URL {
    let folder = FileManager.default.temporaryDirectory.appendingPathComponent("rockbot-tests-\(UUID().uuidString)")
    try? FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
    return folder
}

private func write(_ text: String, to url: URL) throws {
    try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
    try Data(text.utf8).write(to: url)
}

@Test func scanFindsEpisodesGroupedByCollectionAndScene() throws {
    let root = scratch()
    defer { try? FileManager.default.removeItem(at: root) }
    let raw = root.appendingPathComponent("data/raw")
    try write(#"{"scene": "kickoff", "seed": 2, "success": true, "duration": 12.5, "cameras": ["chase", "overhead"]}"#,
              to: raw.appendingPathComponent("scripted/kickoff/episode_0002/meta.json"))
    try write(#"{"scene": "kickoff", "seed": 10, "success": false, "duration": 60}"#,
              to: raw.appendingPathComponent("scripted/kickoff/episode_0010/meta.json"))
    try write(#"{"scene": "corner", "success": true}"#, to: raw.appendingPathComponent("teleop/corner/episode_0000/meta.json"))
    try write("", to: raw.appendingPathComponent("scripted/kickoff/episode_0002/overhead.mp4"))
    try write("", to: raw.appendingPathComponent("scripted/kickoff/episode_0002/chase.mp4"))
    try write("", to: raw.appendingPathComponent("scripted/kickoff/episode_0002/broadcast.mp4"))
    // No meta.json yet means the episode is still being written, so it doesn't count.
    try FileManager.default.createDirectory(at: raw.appendingPathComponent("teleop/corner/episode_0001"), withIntermediateDirectories: true)

    let episodes = EpisodeLibrary.scan(root: root)
    #expect(episodes.map(\.id) == ["scripted/kickoff/episode_0002", "scripted/kickoff/episode_0010", "teleop/corner/episode_0000"])
    #expect(episodes[0].meta.success == true)
    #expect(episodes[0].meta.duration == 12.5)
    #expect(episodes[0].videos.map(\.camera) == ["chase", "overhead", "broadcast"])
    #expect(episodes[1].meta.success == false)
    #expect(episodes[0].number == "0002")
    let groups = EpisodeLibrary.groups(episodes)
    #expect(groups.map(\.id) == ["scripted/kickoff", "teleop/corner"])
    #expect(groups[0].episodes.count == 2)
}

@Test func missingRootMeansNoEpisodes() {
    #expect(EpisodeLibrary.scan(root: URL(fileURLWithPath: "/nonexistent/\(UUID().uuidString)")).isEmpty)
}

@Test func trajectoryReadsColumns() throws {
    let json = """
    {"time": [0.0, 0.1, 0.2], "robot": [[0, 0, 0], [0.1, 0, 0.2], [0.2, 0.05, 0.4]], "ball": [[0.5, 0], [0.5, 0], [0.52, 0.01]],
     "defender": [null, null, null], "command": [[0.2, 0.1], [0.2, 0.1], [0, 0]]}
    """
    let trajectory = try #require(Trajectory(json: Data(json.utf8)))
    #expect(trajectory.count == 3)
    #expect(trajectory.duration == 0.2)
    #expect(!trajectory.hasDefender)
    #expect(trajectory.command[0] == Twist(linear: 0.2, angular: 0.1))
    let middle = try #require(trajectory.sample(at: 0.15))
    #expect(abs(middle.robot.x - 0.15) < 1e-9)
    #expect(abs(middle.robot.theta - 0.3) < 1e-9)
    #expect(abs(middle.ball.x - 0.51) < 1e-9)
}

@Test func trajectoryReadsRowsAndNaN() throws {
    let json = """
    [{"time": 0, "robot": [0, 0, 3.1], "ball": [0.5, 0], "defender": [0.8, 0, 3.14], "command": [0, 0]},
     {"time": 0.1, "robot": [0.01, 0, -3.1], "ball": [0.5, 0], "defender": [NaN, NaN, NaN], "command": [0.1, 0]}]
    """
    let trajectory = try #require(Trajectory(json: Data(json.utf8)))
    #expect(trajectory.count == 2)
    #expect(trajectory.defender[0] == Pose(x: 0.8, y: 0, theta: 3.14))
    #expect(trajectory.defender[1] == nil)
    // The heading should blend the short way around, crossing pi.
    let middle = try #require(trajectory.sample(at: 0.05))
    #expect(abs(abs(middle.robot.theta) - .pi) < 0.01)
}

@Test func trajectoryTimesCountFromTheFirstRow() throws {
    // The live server starts recording whenever Record is pressed, so its time column starts at the sim clock, not zero.
    let json = #"{"time": [0.9, 1.0, 1.1], "robot": [[0, 0, 0], [0.1, 0, 0], [0.2, 0, 0]], "ball": [[1, 0], [1, 0], [1, 0]], "defender": null, "command": [[0, 0], [0, 0], [0, 0]]}"#
    let trajectory = try #require(Trajectory(json: Data(json.utf8)))
    #expect(trajectory.time.map { ($0 * 1000).rounded() / 1000 } == [0, 0.1, 0.2])
    #expect(abs(trajectory.duration - 0.2) < 1e-9)
}

@Test func trajectorySampleClampsToEnds() throws {
    let trajectory = Sample.trajectory
    #expect(trajectory.sample(at: -1)?.robot == trajectory.robot.first)
    #expect(trajectory.sample(at: 1e6)?.robot == trajectory.robot.last)
    #expect(Trajectory.empty.sample(at: 0) == nil)
}

@Test func sampleRolloutScores() throws {
    let time = try #require(Sample.scoreTime(Sample.trajectory))
    #expect(time > 5 && time < 30)
    let miss = Sample.rollout(Sample.starts["kickoff"]!, skill: 0.2)
    #expect(Sample.scoreTime(miss) == nil)
}
