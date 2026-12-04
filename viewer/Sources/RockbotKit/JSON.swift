import Foundation

/// Forgiving readers for JSONSerialization output. The files and replies come from Python, so a field may be missing,
/// an integer may arrive as a float, and numpy's NaN arrives as a bare NaN, which only JSON5 parsing accepts.
enum JSON {
    static func parse(_ data: Data) -> Any? {
        try? JSONSerialization.jsonObject(with: data, options: [.json5Allowed, .fragmentsAllowed])
    }

    static func object(_ data: Data) -> [String: Any]? {
        parse(data) as? [String: Any]
    }

    static func isBoolean(_ value: Any?) -> Bool {
        guard let number = value as? NSNumber else { return false }
        return CFGetTypeID(number) == CFBooleanGetTypeID()
    }

    static func double(_ value: Any?) -> Double? {
        if let number = value as? NSNumber, !isBoolean(number) { return number.doubleValue }
        if let text = value as? String { return Double(text) }
        return nil
    }

    static func int(_ value: Any?) -> Int? {
        guard let number = double(value), number.isFinite else { return nil }
        return Int(number.rounded())
    }

    static func bool(_ value: Any?) -> Bool? {
        if let number = value as? NSNumber { return number.boolValue }
        if let text = value as? String { return ["true", "yes", "1"].contains(text.lowercased()) }
        return nil
    }

    static func string(_ value: Any?) -> String? {
        if let text = value as? String { return text }
        if isBoolean(value), let flag = bool(value) { return flag ? "true" : "false" }
        if let number = double(value) { return format(number) }
        return nil
    }

    static func strings(_ value: Any?) -> [String] {
        (value as? [Any])?.compactMap { string($0) } ?? []
    }

    /// A list of numbers. Null entries become NaN, so rows keep their length.
    static func doubles(_ value: Any?) -> [Double]? {
        guard let list = value as? [Any] else { return nil }
        return list.map { double($0) ?? .nan }
    }

    /// A list of rows, each a list of numbers or null.
    static func rows(_ value: Any?) -> [[Double]?]? {
        guard let list = value as? [Any] else { return nil }
        return list.map { doubles($0) }
    }

    static func format(_ number: Double) -> String {
        if number.isNaN { return "NaN" }
        if number == number.rounded(), abs(number) < 1e15 { return String(Int(number)) }
        let magnitude = abs(number)
        if magnitude >= 1e-3 && magnitude < 1e6 {
            let digits = magnitude < 1 ? 0 : Int(log10(magnitude)) + 1
            var text = String(format: "%.\(max(0, 4 - digits))f", number)
            while text.hasSuffix("0") { text.removeLast() }
            if text.hasSuffix(".") { text.removeLast() }
            return text
        }
        return String(format: "%.3e", number)
    }
}

/// One label and value in an info table.
public struct InfoRow: Hashable, Sendable {
    public var label: String
    public var value: String

    public init(label: String, value: String) {
        self.label = label
        self.value = value
    }
}

public enum Format {
    /// Format a number for a table: integers as they are, other numbers to four decimals without trailing zeros.
    public static func number(_ value: Double) -> String { JSON.format(value) }

    /// Flatten a nested JSON object into rows, with keys sorted and joined by dots.
    public static func rows(_ data: Data, skip: Set<String> = []) -> [InfoRow] {
        guard let object = JSON.object(data) else { return [] }
        var rows: [InfoRow] = []
        flatten(object, prefix: "", skip: skip, into: &rows)
        return rows
    }

    static func flatten(_ object: [String: Any], prefix: String, skip: Set<String>, into rows: inout [InfoRow]) {
        for key in object.keys.sorted() where !skip.contains(key) {
            let label = prefix.isEmpty ? key : "\(prefix).\(key)"
            let value = object[key]
            if let nested = value as? [String: Any] {
                flatten(nested, prefix: label, skip: [], into: &rows)
            } else if let list = value as? [Any] {
                rows.append(InfoRow(label: label, value: "[" + list.map { JSON.string($0) ?? "null" }.joined(separator: ", ") + "]"))
            } else if value is NSNull {
                rows.append(InfoRow(label: label, value: "null"))
            } else {
                rows.append(InfoRow(label: label, value: JSON.string(value) ?? ""))
            }
        }
    }
}
