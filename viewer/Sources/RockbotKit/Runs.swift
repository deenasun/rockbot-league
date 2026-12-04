import Foundation

/// A run folder, runs/<name>/.
public struct RunInfo: Identifiable, Hashable, Sendable {
    public var name: String
    public var folder: URL
    public var status: String?
    public var lastStep: Int?
    public var modified: Date
    public var hasMetrics: Bool

    public init(name: String, folder: URL, status: String?, lastStep: Int?, modified: Date, hasMetrics: Bool = true) {
        self.name = name
        self.folder = folder
        self.status = status
        self.lastStep = lastStep
        self.modified = modified
        self.hasMetrics = hasMetrics
    }

    public var id: String { name }
}

public struct MetricPoint: Hashable, Sendable {
    public var step: Double
    public var value: Double

    public init(step: Double, value: Double) {
        self.step = step
        self.value = value
    }
}

public enum MediaKind: String, Hashable, Sendable {
    case video, image
}

/// One line of media.jsonl.
public struct MediaEntry: Identifiable, Hashable, Sendable {
    public var step: Int
    public var key: String
    public var kind: MediaKind
    public var url: URL
    public var caption: String

    public init(step: Int, key: String, kind: MediaKind, url: URL, caption: String = "") {
        self.step = step
        self.key = key
        self.kind = kind
        self.url = url
        self.caption = caption
    }

    public var id: String { "\(key)@\(step)" }
}

public struct RunData: Hashable, Sendable {
    public var name: String
    public var metrics: [String: [MetricPoint]]
    public var media: [MediaEntry]
    public var summary: [InfoRow]
    public var config: [InfoRow]

    public init(name: String, metrics: [String: [MetricPoint]] = [:], media: [MediaEntry] = [], summary: [InfoRow] = [],
                config: [InfoRow] = []) {
        self.name = name
        self.metrics = metrics
        self.media = media
        self.summary = summary
        self.config = config
    }

    /// The latest value of a metric.
    public func latest(_ key: String) -> Double? { metrics[key]?.last?.value }
}

public enum RunLibrary {
    static let files = ["metrics.jsonl", "media.jsonl", "summary.json", "config.json"]

    /// Find every <root>/runs/*/ folder that holds run files, newest first.
    public static func list(root: URL) -> [RunInfo] {
        var runs: [RunInfo] = []
        for folder in Workspace.folders(in: Workspace.runs(root)) {
            let present = files.map { folder.appendingPathComponent($0) }.filter { FileManager.default.fileExists(atPath: $0.path) }
            if present.isEmpty { continue }
            var status: String?
            var lastStep: Int?
            if let data = try? Data(contentsOf: folder.appendingPathComponent("summary.json")), let summary = JSON.object(data) {
                status = JSON.string(summary["status"])
                lastStep = JSON.int(summary["last_step"])
            }
            let modified = present.compactMap { Workspace.modified($0) }.max() ?? .distantPast
            let hasMetrics = present.contains { $0.lastPathComponent == "metrics.jsonl" }
            runs.append(RunInfo(name: folder.lastPathComponent, folder: folder, status: status, lastStep: lastStep, modified: modified,
                                hasMetrics: hasMetrics))
        }
        return runs.sorted { $0.modified > $1.modified }
    }

    public static func load(_ run: RunInfo) -> RunData {
        load(folder: run.folder, name: run.name)
    }

    public static func load(folder: URL, name: String) -> RunData {
        func text(_ file: String) -> String {
            (try? String(contentsOf: folder.appendingPathComponent(file), encoding: .utf8)) ?? ""
        }
        func data(_ file: String) -> Data { (try? Data(contentsOf: folder.appendingPathComponent(file))) ?? Data() }
        let summary = Format.rows(data("summary.json"))
        let first = ["status", "last_step"].compactMap { label in summary.first { $0.label == label } }
        return RunData(name: name, metrics: metrics(jsonl: text("metrics.jsonl")), media: media(jsonl: text("media.jsonl"), folder: folder),
                       summary: first + summary.filter { $0.label != "status" && $0.label != "last_step" },
                       config: Format.rows(data("config.json")))
    }

    /// A value that changes whenever a run file is rewritten or grows, so the app reloads only when there is something new.
    public static func fingerprint(_ folder: URL) -> String {
        files.map { file in
            let url = folder.appendingPathComponent(file)
            return "\(Workspace.modified(url)?.timeIntervalSince1970 ?? 0):\(Workspace.size(url))"
        }.joined(separator: "|")
    }

    /// Every numeric key from every line, by step. A line without a step uses its line number.
    public static func metrics(jsonl text: String) -> [String: [MetricPoint]] {
        var series: [String: [MetricPoint]] = [:]
        var index = 0
        for line in text.split(whereSeparator: \.isNewline) {
            guard let object = JSON.object(Data(line.utf8)) else { continue }
            let step = JSON.double(object["step"]) ?? Double(index)
            index += 1
            for (key, value) in object where key != "step" && key != "wall_time" {
                var number = JSON.double(value)
                if number == nil, JSON.isBoolean(value) { number = JSON.bool(value) == true ? 1 : 0 }
                guard let number, number.isFinite else { continue }
                series[key, default: []].append(MetricPoint(step: step, value: number))
            }
        }
        for key in series.keys {
            let points = series[key]!
            if zip(points, points.dropFirst()).contains(where: { $0.step > $1.step }) {
                series[key] = points.enumerated().sorted { ($0.element.step, $0.offset) < ($1.element.step, $1.offset) }.map(\.element)
            }
        }
        return series
    }

    public static func media(jsonl text: String, folder: URL) -> [MediaEntry] {
        var entries: [MediaEntry] = []
        for line in text.split(whereSeparator: \.isNewline) {
            guard let object = JSON.object(Data(line.utf8)), let key = JSON.string(object["key"]),
                  let path = JSON.string(object["path"]) else { continue }
            let url = path.hasPrefix("/") ? URL(fileURLWithPath: path) : folder.appendingPathComponent(path)
            let type = JSON.string(object["type"]) ?? ""
            let kind: MediaKind = type == "image" || ["png", "jpg", "jpeg"].contains(url.pathExtension.lowercased()) ? .image : .video
            entries.append(MediaEntry(step: JSON.int(object["step"]) ?? 0, key: key, kind: kind, url: url,
                                      caption: JSON.string(object["caption"]) ?? ""))
        }
        return entries
    }
}

public struct MetricGroup: Identifiable, Hashable, Sendable {
    public var prefix: String
    public var keys: [String]

    public var id: String { prefix }
    public var title: String { prefix.isEmpty ? "other" : prefix }
}

public enum Metrics {
    /// Group keys by the text before the first "/". Groups go in this order: train, val (and val_*), eval, the rest by name,
    /// and finally keys with no "/".
    public static func groups(_ keys: some Sequence<String>) -> [MetricGroup] {
        var byPrefix: [String: [String]] = [:]
        for key in Set(keys) {
            let prefix = key.contains("/") ? String(key[..<key.firstIndex(of: "/")!]) : ""
            byPrefix[prefix, default: []].append(key)
        }
        func rank(_ prefix: String) -> (Int, String) {
            if prefix == "train" { return (0, prefix) }
            if prefix == "val" || prefix.hasPrefix("val_") { return (1, prefix) }
            if prefix == "eval" { return (2, prefix) }
            return prefix.isEmpty ? (4, prefix) : (3, prefix)
        }
        return byPrefix.keys.sorted { rank($0) < rank($1) }.map { prefix in
            MetricGroup(prefix: prefix, keys: byPrefix[prefix]!.sorted { $0.localizedStandardCompare($1) == .orderedAscending })
        }
    }

    /// "train/loss" -> "loss".
    public static func shortName(_ key: String) -> String {
        guard let slash = key.firstIndex(of: "/") else { return key }
        return String(key[key.index(after: slash)...])
    }

    /// Reduce the points to at most `limit` by averaging equal-sized buckets. The last point is kept as is.
    public static func downsample(_ points: [MetricPoint], limit: Int) -> [MetricPoint] {
        guard limit > 1, points.count > limit else { return points }
        var result: [MetricPoint] = []
        let size = Double(points.count) / Double(limit)
        for bucket in 0..<limit {
            let start = Int(Double(bucket) * size)
            let end = min(points.count, Int(Double(bucket + 1) * size))
            if start >= end { continue }
            var step = 0.0
            var value = 0.0
            for point in points[start..<end] {
                step += point.step
                value += point.value
            }
            let count = Double(end - start)
            result.append(MetricPoint(step: step / count, value: value / count))
        }
        result[result.count - 1] = points[points.count - 1]
        return result
    }

    /// The y range for a chart. It covers the values with a little padding, gives a flat line some height, and keeps
    /// both bounds positive on a log scale.
    public static func domain(_ values: [Double], log: Bool = false) -> ClosedRange<Double> {
        let finite = values.filter { $0.isFinite && (!log || $0 > 0) }
        guard let low = finite.min(), let high = finite.max() else { return log ? 0.1...1 : 0...1 }
        if log { return (low / 1.25)...(high * 1.25) }
        let pad = high - low > 1e-12 ? (high - low) * 0.06 : max(abs(high) * 0.1, 1e-6)
        return (low - pad)...(high + pad)
    }

    /// Smooth the values the way TensorBoard does: an exponential moving average, corrected so early values are not pulled toward zero.
    public static func smooth(_ points: [MetricPoint], weight: Double) -> [MetricPoint] {
        guard weight > 0, weight < 1 else { return points }
        var average = 0.0
        var result: [MetricPoint] = []
        for (index, point) in points.enumerated() {
            average = average * weight + (1 - weight) * point.value
            let correction = 1 - pow(weight, Double(index + 1))
            result.append(MetricPoint(step: point.step, value: average / correction))
        }
        return result
    }
}

/// media.jsonl as a table, with one row per step and one column per key.
public struct MediaGrid: Hashable, Sendable {
    public var steps: [Int]
    public var keys: [String]
    public var cells: [String: MediaEntry]

    public init(_ entries: [MediaEntry]) {
        var cells: [String: MediaEntry] = [:]
        for entry in entries { cells[entry.id] = entry }
        self.cells = cells
        steps = Array(Set(entries.map(\.step))).sorted()
        keys = Array(Set(entries.map(\.key))).sorted { $0.localizedStandardCompare($1) == .orderedAscending }
    }

    public func entry(step: Int, key: String) -> MediaEntry? { cells["\(key)@\(step)"] }

    /// A column's heading: the key without its prefix, or the full key if another column would get the same heading.
    public func label(_ key: String) -> String {
        let short = Metrics.shortName(key)
        return keys.contains { $0 != key && Metrics.shortName($0) == short } ? key : short
    }

    /// The closest earlier (offset -1) or later (+1) step that has media in the same column.
    public func neighbor(of entry: MediaEntry, offset: Int) -> MediaEntry? {
        let column = steps.filter { cells["\(entry.key)@\($0)"] != nil }
        guard let index = column.firstIndex(of: entry.step) else { return nil }
        let target = index + offset
        guard column.indices.contains(target) else { return nil }
        return cells["\(entry.key)@\(column[target])"]
    }
}
