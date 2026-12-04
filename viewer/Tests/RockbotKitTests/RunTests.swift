import Foundation
import Testing
@testable import RockbotKit

@Test func metricsReadEveryNumericKeyByStep() {
    let text = """
    {"step": 0, "wall_time": 1.0, "train/loss": 1.5, "train/lr": 0.001}
    {"step": 100, "wall_time": 2.0, "train/loss": 0.9, "note": "warm"}
    {"step": 50, "eval/success": true}

    not json
    {"step": 200, "train/loss": NaN, "eval/success": false}
    """
    let metrics = RunLibrary.metrics(jsonl: text)
    #expect(Set(metrics.keys) == ["train/loss", "train/lr", "eval/success"])
    #expect(metrics["train/loss"] == [MetricPoint(step: 0, value: 1.5), MetricPoint(step: 100, value: 0.9)])
    #expect(metrics["eval/success"] == [MetricPoint(step: 50, value: 1), MetricPoint(step: 200, value: 0)])
}

@Test func outOfOrderStepsAreSorted() {
    let metrics = RunLibrary.metrics(jsonl: "{\"step\": 20, \"a\": 2}\n{\"step\": 10, \"a\": 1}\n")
    #expect(metrics["a"]?.map(\.step) == [10, 20])
}

@Test func groupsPutTrainThenEvalThenTheRest() {
    let groups = Metrics.groups(["eval/success", "train/loss", "perf/fps", "train/lr", "loss", "collect/success", "val_1step/error",
                                 "val/loss", "eval/kickoff/success_rate"])
    #expect(groups.map(\.prefix) == ["train", "val", "val_1step", "eval", "collect", "perf", ""])
    #expect(groups[3].keys == ["eval/kickoff/success_rate", "eval/success"])
    #expect(Metrics.shortName("eval/kickoff/success_rate") == "kickoff/success_rate")
    #expect(groups[0].keys == ["train/loss", "train/lr"])
    #expect(groups.last?.title == "other")
    #expect(Metrics.shortName("train/loss") == "loss")
    #expect(Metrics.shortName("loss") == "loss")
}

@Test func downsampleKeepsTheLastPoint() {
    let points = (0..<1000).map { MetricPoint(step: Double($0), value: Double($0) * 2) }
    let small = Metrics.downsample(points, limit: 100)
    #expect(small.count == 100)
    #expect(small.last == points.last)
    #expect(abs(small[0].value - 9) < 1e-9)
    #expect(Metrics.downsample(Array(points.prefix(10)), limit: 100).count == 10)
}

@Test func chartDomainsHaveRoom() {
    let flat = Metrics.domain([0.001, 0.001])
    #expect(flat.lowerBound < 0.001 && flat.upperBound > 0.001)
    let spread = Metrics.domain([0, 10])
    #expect(spread.lowerBound < 0 && spread.upperBound > 10)
    let log = Metrics.domain([0, 0.01, 1], log: true)
    #expect(log.lowerBound > 0 && log.lowerBound < 0.01 && log.upperBound > 1)
    #expect(Metrics.domain([]) == 0...1)
}

@Test func smoothingStartsAtTheFirstValue() {
    let points = [MetricPoint(step: 0, value: 10), MetricPoint(step: 1, value: 0), MetricPoint(step: 2, value: 0)]
    let smoothed = Metrics.smooth(points, weight: 0.9)
    #expect(abs(smoothed[0].value - 10) < 1e-9)
    #expect(smoothed[1].value < 10 && smoothed[1].value > 0)
    #expect(Metrics.smooth(points, weight: 0) == points)
}

@Test func mediaGridHasARowPerStepAndAColumnPerKey() {
    let folder = URL(fileURLWithPath: "/runs/flow-v1")
    let text = """
    {"step": 2000, "key": "eval/wrong_side", "type": "video", "path": "media/a.mp4", "caption": ""}
    {"step": 2000, "key": "eval/kickoff", "type": "video", "path": "media/b.mp4"}
    {"step": 4000, "key": "eval/wrong_side", "type": "video", "path": "media/c.mp4"}
    {"step": 6000, "key": "eval/samples", "type": "image", "path": "/abs/d.png"}
    """
    let entries = RunLibrary.media(jsonl: text, folder: folder)
    #expect(entries.count == 4)
    #expect(entries[0].url.path == "/runs/flow-v1/media/a.mp4")
    #expect(entries[3].kind == .image)
    #expect(entries[3].url.path == "/abs/d.png")
    let grid = MediaGrid(entries)
    #expect(grid.steps == [2000, 4000, 6000])
    #expect(grid.keys == ["eval/kickoff", "eval/samples", "eval/wrong_side"])
    #expect(grid.entry(step: 4000, key: "eval/kickoff") == nil)
    let first = grid.entry(step: 2000, key: "eval/wrong_side")!
    #expect(grid.neighbor(of: first, offset: 1)?.step == 4000)
    #expect(grid.neighbor(of: first, offset: -1) == nil)
}

@Test func nullAndTextMetricValuesAreSkipped() {
    let metrics = RunLibrary.metrics(jsonl: #"{"step": 1, "train/loss": null, "note": "warmup", "eval/rate": "0.5", "val/loss": 0.3}"# + "\n")
    #expect(metrics["train/loss"] == nil)
    #expect(metrics["note"] == nil)
    #expect(metrics["val/loss"] == [MetricPoint(step: 1, value: 0.3)])
}

@Test func mediaColumnsUseShortNamesUnlessTheyCollide() {
    let url = URL(fileURLWithPath: "/x.mp4")
    let grid = MediaGrid([MediaEntry(step: 0, key: "rollout/wrong_side_1000", kind: .video, url: url),
                          MediaEntry(step: 0, key: "samples/flow_10", kind: .image, url: url),
                          MediaEntry(step: 0, key: "eval/flow_10", kind: .image, url: url)])
    #expect(grid.label("rollout/wrong_side_1000") == "wrong_side_1000")
    #expect(grid.label("samples/flow_10") == "samples/flow_10")
}

@Test func listAndLoadARunFolder() throws {
    let root = FileManager.default.temporaryDirectory.appendingPathComponent("rockbot-runs-\(UUID().uuidString)")
    defer { try? FileManager.default.removeItem(at: root) }
    let run = root.appendingPathComponent("runs/flow-v1")
    try FileManager.default.createDirectory(at: run, withIntermediateDirectories: true)
    try FileManager.default.createDirectory(at: root.appendingPathComponent("runs/empty"), withIntermediateDirectories: true)
    try Data(#"{"status": "running", "last_step": 1200, "train/loss": 0.12, "nested": {"a": 1}}"#.utf8).write(to: run.appendingPathComponent("summary.json"))
    try Data(#"{"model": {"hidden": 256}, "objective": "flow"}"#.utf8).write(to: run.appendingPathComponent("config.json"))
    try Data("{\"step\": 1200, \"train/loss\": 0.12}\n".utf8).write(to: run.appendingPathComponent("metrics.jsonl"))

    let runs = RunLibrary.list(root: root)
    #expect(runs.map(\.name) == ["flow-v1"])
    #expect(runs[0].hasMetrics)
    #expect(runs[0].status == "running")
    #expect(runs[0].lastStep == 1200)
    let data = RunLibrary.load(runs[0])
    #expect(data.summary.first == InfoRow(label: "status", value: "running"))
    #expect(data.summary.contains(InfoRow(label: "nested.a", value: "1")))
    #expect(data.config == [InfoRow(label: "model.hidden", value: "256"), InfoRow(label: "objective", value: "flow")])
    #expect(data.latest("train/loss") == 0.12)
    let before = RunLibrary.fingerprint(run)
    try Data("{\"step\": 1200, \"train/loss\": 0.12}\n{\"step\": 1300, \"train/loss\": 0.11}\n".utf8).write(to: run.appendingPathComponent("metrics.jsonl"))
    #expect(RunLibrary.fingerprint(run) != before)
}

@Test func numbersFormatCompactly() {
    #expect(Format.number(20000) == "20000")
    #expect(Format.number(0.12) == "0.12")
    #expect(Format.number(0.000123) == "1.230e-04")
    #expect(Format.number(1.23456789) == "1.235")
    #expect(Format.number(188.9085) == "188.9")
    #expect(Format.number(0.742) == "0.742")
}

@Test func rootComesFromTheEnvironment() {
    #expect(Workspace.root(environment: ["ROCKBOT_ROOT": "/tmp/x"]).path == "/tmp/x")
    #expect(Workspace.root(environment: [:]).path.hasSuffix("Documents/rockbot-league"))
}
