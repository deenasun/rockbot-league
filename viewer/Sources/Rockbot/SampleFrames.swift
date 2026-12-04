import simd
import SwiftUI
import RockbotKit

/// Fake camera frames for snapshots. The sample state is drawn with Canvas as a simple pinhole camera would see it, so
/// the screenshots show realistic-looking tiles without the sim server.
@MainActor
enum SampleFrames {
    struct Camera {
        var eye: SIMD3<Double>
        var target: SIMD3<Double>
        var up: SIMD3<Double> = [0, 0, 1]
        /// Vertical field of view in degrees.
        var fov: Double
    }

    static func cameras(_ state: SimState) -> [String: Camera] {
        let heading = SIMD3<Double>(cos(state.robot.theta), sin(state.robot.theta), 0)
        let base = SIMD3<Double>(state.robot.x, state.robot.y, 0)
        return [
            "overhead": Camera(eye: [0, 0, 2.6], target: [0, 0, 0], up: [0, 1, 0], fov: 42),
            "onboard": Camera(eye: base + heading * 0.08 + [0, 0, 0.16], target: base + heading * 1.2 + [0, 0, 0.02], fov: 58),
            "chase": Camera(eye: base - heading * 0.6 + [0, 0, 0.42], target: base + heading * 0.45, fov: 58),
            "broadcast": Camera(eye: [-0.2, -2.0, 1.25], target: [0.1, 0, 0], fov: 46),
            "goal": Camera(eye: [1.45, 0, 0.4], target: [0, 0, 0], fov: 56),
        ]
    }

    static func frame(_ name: String, state: SimState, size: CGSize) -> CGImage? {
        guard let camera = cameras(state)[name] else { return nil }
        let view = Canvas { context, size in
            draw(camera, onboard: name == "onboard", state: state, context: &context, size: size)
        }
        .frame(width: size.width, height: size.height)
        let renderer = ImageRenderer(content: view)
        renderer.scale = 1
        return renderer.cgImage
    }

    struct Projector {
        let eye: SIMD3<Double>
        let right: SIMD3<Double>
        let up: SIMD3<Double>
        let forward: SIMD3<Double>
        let focal: Double
        let center: CGPoint

        init(_ camera: Camera, size: CGSize) {
            eye = camera.eye
            forward = simd_normalize(camera.target - camera.eye)
            right = simd_normalize(simd_cross(forward, camera.up))
            up = simd_cross(right, forward)
            focal = Double(size.height / 2) / tan(camera.fov * .pi / 360)
            center = CGPoint(x: size.width / 2, y: size.height / 2)
        }

        func view(_ point: SIMD3<Double>) -> SIMD3<Double> {
            let offset = point - eye
            return [simd_dot(offset, right), simd_dot(offset, up), simd_dot(offset, forward)]
        }

        func screen(_ viewPoint: SIMD3<Double>) -> CGPoint {
            CGPoint(x: center.x + focal * viewPoint.x / viewPoint.z, y: center.y - focal * viewPoint.y / viewPoint.z)
        }

        /// Cut a polygon in the world down to the part in front of the camera.
        func polygon(_ points: [SIMD3<Double>]) -> Path? {
            let near = 0.03
            let input = points.map(view)
            var output: [SIMD3<Double>] = []
            for index in input.indices {
                let current = input[index]
                let previous = input[(index + input.count - 1) % input.count]
                if (current.z > near) != (previous.z > near) {
                    let t = (near - previous.z) / (current.z - previous.z)
                    output.append(previous + (current - previous) * t)
                }
                if current.z > near { output.append(current) }
            }
            guard output.count >= 3 else { return nil }
            var path = Path()
            path.move(to: screen(output[0]))
            for point in output.dropFirst() { path.addLine(to: screen(point)) }
            path.closeSubpath()
            return path
        }

        func polyline(_ points: [SIMD3<Double>]) -> Path {
            var path = Path()
            var drawing = false
            for point in points {
                let viewPoint = view(point)
                if viewPoint.z > 0.03 {
                    if drawing { path.addLine(to: screen(viewPoint)) } else { path.move(to: screen(viewPoint)) }
                    drawing = true
                } else {
                    drawing = false
                }
            }
            return path
        }
    }

    private enum Solid {
        case wall(SIMD2<Double>, SIMD2<Double>, Color)
        case ball(Position)
        case robot(Pose, Color)

        var anchor: SIMD3<Double> {
            switch self {
            case .wall(let a, let b, _): return [(a.x + b.x) / 2, (a.y + b.y) / 2, 0.05]
            case .ball(let ball): return [ball.x, ball.y, 0.05]
            case .robot(let pose, _): return [pose.x, pose.y, 0.1]
            }
        }
    }

    static func draw(_ camera: Camera, onboard: Bool, state: SimState, context: inout GraphicsContext, size: CGSize) {
        let projector = Projector(camera, size: size)
        context.fill(Path(CGRect(origin: .zero, size: size)),
                     with: .linearGradient(Gradient(colors: [Theme.hex(0x1a1f25), Theme.hex(0x2c3239)]), startPoint: .zero,
                                           endPoint: CGPoint(x: 0, y: size.height)))
        func fill(_ points: [SIMD3<Double>], _ color: Color) {
            if let path = projector.polygon(points) { context.fill(path, with: .color(color)) }
        }
        let halfLength = state.field.length / 2
        let halfWidth = state.field.width / 2
        let halfGoal = state.field.goalWidth / 2
        let depth = Field.goalDepth
        fill([[-4, -4, 0], [4, -4, 0], [4, 4, 0], [-4, 4, 0]], Theme.hex(0x3b4046))
        fill([[-halfLength, -halfWidth, 0], [halfLength, -halfWidth, 0], [halfLength, halfWidth, 0], [-halfLength, halfWidth, 0]], Theme.hex(0x2f6b3d))
        fill([[halfLength, -halfGoal, 0], [halfLength + depth, -halfGoal, 0], [halfLength + depth, halfGoal, 0], [halfLength, halfGoal, 0]],
             Theme.hex(0x275a33))
        let circle = (0...40).map { index -> SIMD3<Double> in
            let angle = Double(index) / 40 * 2 * .pi
            return [0.2 * cos(angle), 0.2 * sin(angle), 0.001]
        }
        context.stroke(projector.polyline(circle), with: .color(.white.opacity(0.45)), lineWidth: 1)
        context.stroke(projector.polyline([[0, -halfWidth, 0.001], [0, halfWidth, 0.001]]), with: .color(.white.opacity(0.45)), lineWidth: 1)
        for pose in state.plan {
            let disc = (0..<10).map { index -> SIMD3<Double> in
                let angle = Double(index) / 10 * 2 * .pi
                return [pose.x + 0.016 * cos(angle), pose.y + 0.016 * sin(angle), 0.002]
            }
            fill(disc, Theme.plan)
        }

        let wallColor = Theme.hex(0xc5cbd2)
        let netColor = Theme.hex(0xe9edf1).opacity(0.6)
        var solids: [Solid] = [
            .wall([-halfLength, halfWidth], [halfLength, halfWidth], wallColor),
            .wall([-halfLength, -halfWidth], [halfLength, -halfWidth], wallColor),
            .wall([-halfLength, -halfWidth], [-halfLength, halfWidth], wallColor),
            .wall([halfLength, -halfWidth], [halfLength, -halfGoal], wallColor),
            .wall([halfLength, halfGoal], [halfLength, halfWidth], wallColor),
            .wall([halfLength, halfGoal], [halfLength + depth, halfGoal], netColor),
            .wall([halfLength, -halfGoal], [halfLength + depth, -halfGoal], netColor),
            .wall([halfLength + depth, -halfGoal], [halfLength + depth, halfGoal], netColor),
            .ball(state.ball),
        ]
        if !onboard { solids.append(.robot(state.robot, Theme.hex(0x2b2f35))) }
        if let defender = state.defender { solids.append(.robot(defender, Theme.hex(0x5a2a2a))) }
        solids.sort { simd_length($0.anchor - camera.eye) > simd_length($1.anchor - camera.eye) }

        for solid in solids {
            switch solid {
            case .wall(let a, let b, let color):
                fill([[a.x, a.y, 0], [b.x, b.y, 0], [b.x, b.y, 0.1], [a.x, a.y, 0.1]], color)
                context.stroke(projector.polyline([[a.x, a.y, 0.1], [b.x, b.y, 0.1]]), with: .color(.white.opacity(0.8)), lineWidth: 1)
            case .ball(let ball):
                let viewPoint = projector.view([ball.x, ball.y, Field.ballRadius])
                guard viewPoint.z > 0.05 else { continue }
                let radius = projector.focal * Field.ballRadius / viewPoint.z
                let center = projector.screen(viewPoint)
                context.fill(Path(ellipseIn: CGRect(center: center, radius: radius)), with: .color(Theme.ball))
                context.fill(Path(ellipseIn: CGRect(center: CGPoint(x: center.x - radius * 0.3, y: center.y - radius * 0.3), radius: radius * 0.35)),
                             with: .color(.white.opacity(0.35)))
            case .robot(let pose, let color):
                robot(pose, color: color, projector: projector, context: &context)
            }
        }
    }

    /// Draw the Burger as a dark cylinder with a lighter top and the LiDAR on it.
    private static func robot(_ pose: Pose, color: Color, projector: Projector, context: inout GraphicsContext) {
        func ring(_ radius: Double, _ height: Double) -> [SIMD3<Double>] {
            (0..<20).map { index in
                let angle = Double(index) / 20 * 2 * .pi
                return [pose.x + radius * cos(angle), pose.y + radius * sin(angle), height]
            }
        }
        let body = ring(Field.robotRadius, 0.01) + ring(Field.robotRadius, 0.17)
        guard body.allSatisfy({ projector.view($0).z > 0.05 }) else { return }
        let outline = hull(body.map { projector.screen(projector.view($0)) })
        var path = Path()
        path.addLines(outline)
        path.closeSubpath()
        context.fill(path, with: .color(color))
        if let top = projector.polygon(ring(Field.robotRadius, 0.17)) { context.fill(top, with: .color(color.opacity(0.6))) }
        if let top = projector.polygon(ring(Field.robotRadius, 0.17)) { context.stroke(top, with: .color(.white.opacity(0.25)), lineWidth: 1) }
        let turret = ring(0.035, 0.2)
        if let path = projector.polygon(turret) { context.fill(path, with: .color(Theme.hex(0x111316))) }
        let nose: [SIMD3<Double>] = [[pose.x + cos(pose.theta) * 0.09, pose.y + sin(pose.theta) * 0.09, 0.172],
                                     [pose.x + cos(pose.theta + 2.6) * 0.05, pose.y + sin(pose.theta + 2.6) * 0.05, 0.172],
                                     [pose.x + cos(pose.theta - 2.6) * 0.05, pose.y + sin(pose.theta - 2.6) * 0.05, 0.172]]
        if let path = projector.polygon(nose) { context.fill(path, with: .color(Theme.robot)) }
    }

    /// The convex hull of the points, using Andrew's monotone chain algorithm.
    private static func hull(_ points: [CGPoint]) -> [CGPoint] {
        let sorted = points.sorted { $0.x == $1.x ? $0.y < $1.y : $0.x < $1.x }
        guard sorted.count > 2 else { return sorted }
        func turn(_ o: CGPoint, _ a: CGPoint, _ b: CGPoint) -> CGFloat { (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x) }
        var lower: [CGPoint] = []
        for point in sorted {
            while lower.count >= 2 && turn(lower[lower.count - 2], lower[lower.count - 1], point) <= 0 { lower.removeLast() }
            lower.append(point)
        }
        var upper: [CGPoint] = []
        for point in sorted.reversed() {
            while upper.count >= 2 && turn(upper[upper.count - 2], upper[upper.count - 1], point) <= 0 { upper.removeLast() }
            upper.append(point)
        }
        return Array(lower.dropLast() + upper.dropLast())
    }
}
