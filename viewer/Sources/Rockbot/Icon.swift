import SwiftUI

/// The logo, drawn in code: the field from above with the goal on the right, the ball, and the robot as a triangle
/// whose plan curves around behind the ball. The Dock icon is rendered from this same view, so the two always match.
struct AppMark: View {
    var size: CGFloat

    var body: some View {
        Canvas { context, canvas in
            let s = canvas.width
            let tile = Path(roundedRect: CGRect(origin: .zero, size: canvas), cornerRadius: s * 0.225, style: .continuous)
            context.fill(tile, with: .linearGradient(Gradient(colors: [Theme.hex(0x1b2430), Theme.hex(0x090c10)]),
                                                     startPoint: .zero, endPoint: CGPoint(x: s, y: s)))
            let field = CGRect(x: s * 0.13, y: s * 0.25, width: s * 0.66, height: s * 0.5)
            context.fill(Path(roundedRect: field, cornerRadius: s * 0.02), with: .color(Theme.hex(0x1c4a2b)))
            var center = Path()
            center.move(to: CGPoint(x: field.midX, y: field.minY))
            center.addLine(to: CGPoint(x: field.midX, y: field.maxY))
            context.stroke(center, with: .color(Theme.hex(0x2f6340)), lineWidth: s * 0.012)
            context.stroke(Path(roundedRect: field, cornerRadius: s * 0.02), with: .color(Theme.hex(0x9aa5b3)), lineWidth: s * 0.026)

            let goal = CGRect(x: field.maxX, y: s * 0.415, width: s * 0.075, height: s * 0.17)
            context.fill(Path(goal), with: .color(Theme.hex(0x090c10)))
            context.fill(Path(goal), with: .color(Theme.goal.opacity(0.22)))
            var net = Path()
            net.move(to: CGPoint(x: goal.minX, y: goal.minY))
            net.addLine(to: CGPoint(x: goal.maxX, y: goal.minY))
            net.addLine(to: CGPoint(x: goal.maxX, y: goal.maxY))
            net.addLine(to: CGPoint(x: goal.minX, y: goal.maxY))
            context.stroke(net, with: .color(Theme.goal), lineWidth: s * 0.02)

            let ball = CGPoint(x: s * 0.6, y: s * 0.47)
            var plan = Path()
            plan.move(to: CGPoint(x: s * 0.3, y: s * 0.62))
            plan.addCurve(to: CGPoint(x: s * 0.49, y: s * 0.5), control1: CGPoint(x: s * 0.38, y: s * 0.68), control2: CGPoint(x: s * 0.42, y: s * 0.53))
            context.stroke(plan, with: .color(Theme.plan), style: StrokeStyle(lineWidth: s * 0.022, lineCap: .round, dash: [s * 0.001, s * 0.045]))
            context.fill(Path(ellipseIn: CGRect(center: ball, radius: s * 0.055)), with: .color(Theme.ball))

            let robot = CGPoint(x: s * 0.28, y: s * 0.6)
            let angle = -0.55
            func corner(_ offset: Double, _ distance: Double) -> CGPoint {
                CGPoint(x: robot.x + cos(angle + offset) * distance, y: robot.y + sin(angle + offset) * distance)
            }
            var triangle = Path()
            triangle.move(to: corner(0, s * 0.12))
            triangle.addLine(to: corner(2.45, s * 0.09))
            triangle.addLine(to: corner(-2.45, s * 0.09))
            triangle.closeSubpath()
            context.fill(triangle, with: .color(Theme.robot))
        }
        .frame(width: size, height: size)
    }
}

struct AppIconView: View {
    var body: some View {
        // A macOS icon is drawn in a 1024-point canvas with a margin around it. Apple's grid puts the icon at 824 points.
        AppMark(size: 824)
            .shadow(color: .black.opacity(0.3), radius: 18, y: 10)
            .frame(width: 1024, height: 1024)
    }
}
