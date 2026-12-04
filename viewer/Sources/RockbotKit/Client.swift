import Foundation

public enum SimError: LocalizedError, Equatable {
    case server(String)
    case status(Int)
    case unreadable

    public var errorDescription: String? {
        switch self {
        case .server(let message): return message
        case .status(let code): return "HTTP \(code)"
        case .unreadable: return "unreadable reply"
        }
    }
}

/// Talks to the live sim server in rockbot_core/sim/server.py, which sends JSON over plain HTTP on 127.0.0.1.
public final class SimClient: Sendable {
    public let base: URL
    private let session: URLSession

    public init(base: URL) {
        self.base = base
        let configuration = URLSessionConfiguration.ephemeral
        configuration.timeoutIntervalForRequest = 2
        configuration.httpMaximumConnectionsPerHost = 12
        configuration.requestCachePolicy = .reloadIgnoringLocalCacheData
        configuration.urlCache = nil
        session = URLSession(configuration: configuration)
    }

    /// "127.0.0.1:8765" or "http://127.0.0.1:8765/" to a base URL.
    public static func url(from text: String) -> URL? {
        var value = text.trimmingCharacters(in: .whitespacesAndNewlines)
        if value.isEmpty { return nil }
        if !value.contains("://") { value = "http://" + value }
        while value.hasSuffix("/") { value.removeLast() }
        guard let url = URL(string: value), let scheme = url.scheme, scheme == "http" || scheme == "https",
              let host = url.host, !host.isEmpty else { return nil }
        return url
    }

    public func info() async throws -> SimInfo {
        guard let info = SimInfo(json: try await get("info")) else { throw SimError.unreadable }
        return info
    }

    public func state() async throws -> SimState {
        guard let state = SimState(json: try await get("state")) else { throw SimError.unreadable }
        return state
    }

    /// Fetch the latest JPEG from one camera.
    public func frame(camera: String, width: Int? = nil, height: Int? = nil) async throws -> Data {
        var query = [URLQueryItem(name: "camera", value: camera)]
        if let width { query.append(URLQueryItem(name: "width", value: String(width))) }
        if let height { query.append(URLQueryItem(name: "height", value: String(height))) }
        return try await get("frame", query: query)
    }

    public func command(_ twist: Twist) async throws {
        try await post("cmd", ["linear": twist.linear, "angular": twist.angular])
    }

    public func reset(scene: String?, seed: Int?) async throws {
        var body: [String: Any] = [:]
        if let scene { body["scene"] = scene }
        if let seed { body["seed"] = seed }
        try await post("reset", body)
    }

    public func mode(_ mode: SimMode, checkpoint: String?) async throws {
        var body: [String: Any] = ["mode": mode.rawValue]
        if mode == .policy, let checkpoint { body["checkpoint"] = checkpoint }
        try await post("mode", body)
    }

    public func pause(_ paused: Bool) async throws {
        try await post("pause", ["paused": paused])
    }

    public func step() async throws {
        try await post("step", [:])
    }

    public func record(_ on: Bool) async throws {
        try await post("record", ["on": on])
    }

    public func speed(_ factor: Double) async throws {
        try await post("speed", ["factor": factor])
    }

    private func get(_ path: String, query: [URLQueryItem] = []) async throws -> Data {
        guard var components = URLComponents(url: base.appendingPathComponent(path), resolvingAgainstBaseURL: false) else {
            throw SimError.unreadable
        }
        if !query.isEmpty { components.queryItems = query }
        guard let url = components.url else { throw SimError.unreadable }
        let (data, response) = try await session.data(from: url)
        try check(data, response)
        return data
    }

    private func post(_ path: String, _ body: [String: Any]) async throws {
        var request = URLRequest(url: base.appendingPathComponent(path))
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.httpBody = try JSONSerialization.data(withJSONObject: body)
        let (data, response) = try await session.data(for: request)
        try check(data, response)
        if let reply = JSON.object(data), JSON.bool(reply["ok"]) == false {
            throw SimError.server(JSON.string(reply["error"]) ?? "refused")
        }
    }

    private func check(_ data: Data, _ response: URLResponse) throws {
        guard let http = response as? HTTPURLResponse else { throw SimError.unreadable }
        if (200..<300).contains(http.statusCode) { return }
        if let reply = JSON.object(data), let message = JSON.string(reply["error"]) { throw SimError.server(message) }
        throw SimError.status(http.statusCode)
    }
}
