import Foundation

/// Field measurements, robot speed limits and update rates. These are the same numbers as in rockbot_core/field.py.
public enum Field {
    public static let length = 2.0
    public static let width = 1.5
    public static let goalWidth = 0.40
    public static let goalDepth = 0.15
    public static let ballRadius = 0.05
    public static let robotRadius = 0.105
    public static let maxLinear = 0.22
    public static let maxAngular = 2.84
    public static let controlDt = 0.05
    public static let planDt = 0.2
    public static let waypointDt = 0.25
    public static let chunkSize = 8
}

public struct Pose: Hashable, Sendable {
    public var x: Double
    public var y: Double
    public var theta: Double

    public init(x: Double, y: Double, theta: Double) {
        self.x = x
        self.y = y
        self.theta = theta
    }

    /// Read a pose from a row [x, y, theta]. A scene with no defender records NaN, which becomes nil.
    public init?(_ values: [Double]?) {
        guard let values, values.count >= 2, values[0].isFinite, values[1].isFinite else { return nil }
        let theta = values.count >= 3 && values[2].isFinite ? values[2] : 0
        self.init(x: values[0], y: values[1], theta: theta)
    }

    public var position: Position { Position(x: x, y: y) }
}

public struct Position: Hashable, Sendable {
    public var x: Double
    public var y: Double

    public init(x: Double, y: Double) {
        self.x = x
        self.y = y
    }

    public init?(_ values: [Double]?) {
        guard let values, values.count >= 2, values[0].isFinite, values[1].isFinite else { return nil }
        self.init(x: values[0], y: values[1])
    }
}

/// A drive command: forward speed in m/s and turning rate in rad/s.
public struct Twist: Hashable, Sendable {
    public var linear: Double
    public var angular: Double

    public init(linear: Double, angular: Double) {
        self.linear = linear
        self.angular = angular
    }

    public static let zero = Twist(linear: 0, angular: 0)
}

public struct FieldSize: Hashable, Sendable {
    public var length: Double
    public var width: Double
    public var goalWidth: Double

    public init(length: Double, width: Double, goalWidth: Double) {
        self.length = length
        self.width = width
        self.goalWidth = goalWidth
    }

    public static let standard = FieldSize(length: Field.length, width: Field.width, goalWidth: Field.goalWidth)
}

public func wrapAngle(_ angle: Double) -> Double {
    var value = (angle + .pi).truncatingRemainder(dividingBy: 2 * .pi)
    if value < 0 { value += 2 * .pi }
    return value - .pi
}

/// The same goal_scored check as in rockbot_core/field.py.
public func goalScored(_ ball: Position, field: FieldSize = .standard) -> Bool {
    ball.x > field.length / 2 && abs(ball.y) < field.goalWidth / 2
}
