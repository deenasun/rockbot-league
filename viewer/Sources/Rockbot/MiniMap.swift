import SwiftUI
import RockbotKit

/// Everything the top-down map can draw. The Live screen fills in the robot, ball, defender, plan, samples and trail.
/// The Replay screen fills in the paths and places the markers at the timeline's current time.
struct MapScene: Equatable {
    var field: FieldSize = .standard
    var robot: Pose?
    var ball: Position?
    var defender: Pose?
    var plan: [Pose] = []
    var samples: [[Pose]] = []
    var trail: [Position] = []
    var robotPath: [Position] = []
    var ballPath: [Position] = []
    var defenderPath: [Position] = []
    var scored = false
}

/// Converts field meters to view points. The field's center is in the middle of the view, x points right and y points
/// up. Space for the goal's depth is left at both ends, so the field stays centered.
struct MapTransform {
    static let margin = 0.05
    let scale: Double
    let center: CGPoint

    init(field: FieldSize, size: CGSize) {
        let spanX = field.length + 2 * (Field.goalDepth + MapTransform.margin)
        let spanY = field.width + 2 * MapTransform.margin
        scale = min(size.width / spanX, size.height / spanY)
        center = CGPoint(x: size.width / 2, y: size.height / 2)
    }

    static func aspect(_ field: FieldSize) -> CGFloat {
        (field.length + 2 * (Field.goalDepth + margin)) / (field.width + 2 * margin)
    }

    func point(_ x: Double, _ y: Double) -> CGPoint {
        CGPoint(x: center.x + x * scale, y: center.y - y * scale)
    }

    func length(_ meters: Double) -> CGFloat { meters * scale }
}

struct MiniMap: View {
    var scene: MapScene

    var body: some View {
        Canvas { context, size in
            MapDrawing.draw(scene, in: &context, size: size)
        }
        .aspectRatio(MapTransform.aspect(scene.field), contentMode: .fit)
    }
}

enum MapDrawing {
    static func draw(_ scene: MapScene, in context: inout GraphicsContext, size: CGSize) {
        let map = MapTransform(field: scene.field, size: size)
        let halfLength = scene.field.length / 2
        let halfWidth = scene.field.width / 2
        let halfGoal = scene.field.goalWidth / 2
        let unit = max(0.8, size.width / 360)

        let floorCorner = map.point(-halfLength, halfWidth)
        let floor = CGRect(x: floorCorner.x, y: floorCorner.y, width: map.length(scene.field.length), height: map.length(scene.field.width))
        context.fill(Path(floor), with: .color(Theme.field))
        var markings = Path()
        markings.move(to: map.point(0, halfWidth))
        markings.addLine(to: map.point(0, -halfWidth))
        markings.addEllipse(in: CGRect(center: map.point(0, 0), radius: map.length(0.2)))
        context.stroke(markings, with: .color(Theme.fieldLine), lineWidth: unit)

        let goalCorner = map.point(halfLength, halfGoal)
        let goalBox = CGRect(x: goalCorner.x, y: goalCorner.y, width: map.length(Field.goalDepth), height: map.length(scene.field.goalWidth))
        context.fill(Path(goalBox), with: .color(scene.scored ? Theme.good.opacity(0.45) : Theme.goal.opacity(0.08)))
        var net = Path()
        net.move(to: map.point(halfLength, halfGoal))
        net.addLine(to: map.point(halfLength + Field.goalDepth, halfGoal))
        net.addLine(to: map.point(halfLength + Field.goalDepth, -halfGoal))
        net.addLine(to: map.point(halfLength, -halfGoal))
        context.stroke(net, with: .color(Theme.goal.opacity(0.75)), lineWidth: unit * 1.2)

        var walls = Path()
        walls.move(to: map.point(halfLength, halfGoal))
        walls.addLine(to: map.point(halfLength, halfWidth))
        walls.addLine(to: map.point(-halfLength, halfWidth))
        walls.addLine(to: map.point(-halfLength, -halfWidth))
        walls.addLine(to: map.point(halfLength, -halfWidth))
        walls.addLine(to: map.point(halfLength, -halfGoal))
        context.stroke(walls, with: .color(Theme.wall), style: StrokeStyle(lineWidth: max(2, map.length(0.025)), lineCap: .square, lineJoin: .miter))
        for y in [halfGoal, -halfGoal] {
            context.fill(Path(ellipseIn: CGRect(center: map.point(halfLength, y), radius: max(2, map.length(0.016)))), with: .color(Theme.goal))
        }

        stroke(scene.defenderPath, color: Theme.defender.opacity(0.5), width: 1.2 * unit, map: map, context: &context)
        stroke(scene.ballPath, color: Theme.ball.opacity(0.75), width: 1.2 * unit, dash: [3 * unit, 2.5 * unit], map: map, context: &context)
        stroke(scene.robotPath, color: Theme.robot.opacity(0.6), width: 1.5 * unit, map: map, context: &context)
        stroke(scene.trail, color: Theme.robot.opacity(0.35), width: unit, map: map, context: &context)

        let start = scene.robot.map { [$0.position] } ?? []
        for chunk in scene.samples {
            stroke(start + chunk.map(\.position), color: Theme.plan.opacity(0.22), width: unit, map: map, context: &context)
        }
        if !scene.plan.isEmpty {
            stroke(start + scene.plan.map(\.position), color: Theme.plan, width: 1.6 * unit, map: map, context: &context)
            for pose in scene.plan {
                let point = map.point(pose.x, pose.y)
                var tick = Path()
                tick.move(to: point)
                tick.addLine(to: map.point(pose.x + cos(pose.theta) * 0.045, pose.y + sin(pose.theta) * 0.045))
                context.stroke(tick, with: .color(Theme.plan.opacity(0.8)), lineWidth: unit)
                context.fill(Path(ellipseIn: CGRect(center: point, radius: 2.2 * unit)), with: .color(Theme.plan))
            }
        }

        if let defender = scene.defender { robot(defender, color: Theme.defender, map: map, context: &context) }
        if let ball = scene.ball {
            let radius = max(3, map.length(Field.ballRadius))
            context.fill(Path(ellipseIn: CGRect(center: map.point(ball.x, ball.y), radius: radius)), with: .color(Theme.ball))
            context.stroke(Path(ellipseIn: CGRect(center: map.point(ball.x, ball.y), radius: radius)), with: .color(.black.opacity(0.35)), lineWidth: 0.8)
        }
        if let robot = scene.robot { self.robot(robot, color: Theme.robot, map: map, context: &context) }
    }

    /// Draw the robot's outline as a faint disc and its heading as a solid triangle.
    static func robot(_ pose: Pose, color: Color, map: MapTransform, context: inout GraphicsContext) {
        let center = map.point(pose.x, pose.y)
        let radius = max(5, map.length(Field.robotRadius))
        let footprint = Path(ellipseIn: CGRect(center: center, radius: radius))
        context.fill(footprint, with: .color(color.opacity(0.16)))
        context.stroke(footprint, with: .color(color.opacity(0.6)), lineWidth: 1)
        let angle = -pose.theta
        func corner(_ offset: Double, _ distance: Double) -> CGPoint {
            CGPoint(x: center.x + cos(angle + offset) * distance, y: center.y + sin(angle + offset) * distance)
        }
        var triangle = Path()
        triangle.move(to: corner(0, radius * 0.95))
        triangle.addLine(to: corner(2.45, radius * 0.72))
        triangle.addLine(to: corner(-2.45, radius * 0.72))
        triangle.closeSubpath()
        context.fill(triangle, with: .color(color))
    }

    static func stroke(_ points: [Position], color: Color, width: CGFloat, dash: [CGFloat] = [], map: MapTransform,
                       context: inout GraphicsContext) {
        guard points.count > 1 else { return }
        var path = Path()
        path.move(to: map.point(points[0].x, points[0].y))
        for point in points.dropFirst() { path.addLine(to: map.point(point.x, point.y)) }
        context.stroke(path, with: .color(color), style: StrokeStyle(lineWidth: width, lineCap: .round, lineJoin: .round, dash: dash))
    }
}
