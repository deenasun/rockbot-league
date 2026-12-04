import Foundation

/// Manual driving in the style of turtlebot3_teleop_key. w and x change the forward speed by 0.01 m/s, a and d change
/// the turning rate by 0.1 rad/s, and s or space stops. Speeds stay within the Burger's limits. The arrow keys drive
/// only while held, and a gamepad's left stick drives while pushed and stops when released.
public struct Teleop: Hashable, Sendable {
    public static let linearStep = 0.01
    public static let angularStep = 0.1
    public static let arrowLinear = Field.maxLinear
    public static let arrowAngular = Field.maxAngular / 2
    public static let deadZone = 0.12

    public enum Key: Sendable {
        case faster, slower, left, right, stop

        /// The teleop_key command for a typed character.
        public init?(character: String) {
            switch character.lowercased() {
            case "w": self = .faster
            case "x": self = .slower
            case "a": self = .left
            case "d": self = .right
            case "s", " ": self = .stop
            default: return nil
            }
        }
    }

    public enum Arrow: Hashable, Sendable {
        case up, down, left, right
    }

    public private(set) var linear = 0.0
    public private(set) var angular = 0.0
    public private(set) var held: Set<Arrow> = []
    public private(set) var stickDriving = false

    public init() {}

    public var command: Twist { Twist(linear: linear, angular: angular) }

    public mutating func press(_ key: Key) {
        switch key {
        case .faster: linear = Teleop.clamp(Teleop.round(linear + Teleop.linearStep, 100), Field.maxLinear)
        case .slower: linear = Teleop.clamp(Teleop.round(linear - Teleop.linearStep, 100), Field.maxLinear)
        case .left: angular = Teleop.clamp(Teleop.round(angular + Teleop.angularStep, 10), Field.maxAngular)
        case .right: angular = Teleop.clamp(Teleop.round(angular - Teleop.angularStep, 10), Field.maxAngular)
        case .stop:
            linear = 0
            angular = 0
        }
    }

    public mutating func hold(_ arrow: Arrow) {
        held.insert(arrow)
        applyArrows(arrow)
    }

    public mutating func release(_ arrow: Arrow) {
        guard held.contains(arrow) else { return }
        held.remove(arrow)
        applyArrows(arrow)
    }

    /// The window lost keyboard focus, so treat every key as released.
    public mutating func releaseAll() {
        for arrow in held { release(arrow) }
    }

    /// The left stick position, with x to the right and y up, each in -1...1.
    public mutating func stick(x: Double, y: Double) {
        if (x * x + y * y).squareRoot() > Teleop.deadZone {
            linear = Teleop.clamp(y * Field.maxLinear, Field.maxLinear)
            angular = Teleop.clamp(-x * Field.maxAngular, Field.maxAngular)
            stickDriving = true
        } else if stickDriving {
            linear = 0
            angular = 0
            stickDriving = false
        }
    }

    private mutating func applyArrows(_ changed: Arrow) {
        if changed == .up || changed == .down {
            let direction = (held.contains(.up) ? 1.0 : 0.0) - (held.contains(.down) ? 1.0 : 0.0)
            linear = direction * Teleop.arrowLinear
        } else {
            let direction = (held.contains(.left) ? 1.0 : 0.0) - (held.contains(.right) ? 1.0 : 0.0)
            angular = direction * Teleop.arrowAngular
        }
    }

    static func clamp(_ value: Double, _ limit: Double) -> Double {
        min(max(value, -limit), limit)
    }

    static func round(_ value: Double, _ scale: Double) -> Double {
        (value * scale).rounded() / scale
    }
}
