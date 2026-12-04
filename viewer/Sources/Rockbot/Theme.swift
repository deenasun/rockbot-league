import AppKit
import SwiftUI

/// The app's dark color palette: near-black panels, one cyan accent, and a fixed color for each object on the field,
/// so the map, the charts and the camera labels all use the same colors.
enum Theme {
    static let background = hex(0x0a0d11)
    static let panel = hex(0x10141a)
    static let raised = hex(0x161b23)
    static let control = hex(0x1c232d)
    static let controlPressed = hex(0x27313e)
    static let border = hex(0x232b36)
    static let text = hex(0xd5dbe3)
    static let muted = hex(0x8a94a1)
    static let faint = hex(0x56606c)
    static let accent = hex(0x46c2e0)
    static let good = hex(0x47c27f)
    static let bad = hex(0xe5534b)
    static let record = hex(0xff4d4d)

    static let field = hex(0x14231a)
    static let fieldLine = hex(0x24382b)
    static let wall = hex(0x7a8594)
    static let goal = hex(0xeef2f6)
    static let robot = hex(0x46c2e0)
    static let ball = hex(0xff8a3d)
    static let defender = hex(0xe5534b)
    static let plan = hex(0xf5d547)

    static let runColors = [0x46c2e0, 0xff8a3d, 0xb48cf2, 0x47c27f, 0xf5d547, 0xe07fb4, 0x5b8def, 0xe5534b].map(hex)

    static func hex(_ value: UInt32) -> Color {
        Color(.sRGB, red: Double((value >> 16) & 0xff) / 255, green: Double((value >> 8) & 0xff) / 255,
              blue: Double(value & 0xff) / 255, opacity: 1)
    }
}

enum Fonts {
    static func label(_ size: CGFloat = 10) -> Font { .system(size: size, weight: .semibold, design: .monospaced) }
    static func mono(_ size: CGFloat = 11.5, _ weight: Font.Weight = .regular) -> Font { .system(size: size, weight: weight, design: .monospaced) }
    static func ui(_ size: CGFloat = 12, _ weight: Font.Weight = .regular) -> Font { .system(size: size, weight: weight) }
}

/// A small label in monospaced capitals that names a panel or a value.
struct Eyebrow: View {
    var text: String
    var color: Color = Theme.muted

    var body: some View {
        Text(text.uppercased())
            .font(Fonts.label(9.5))
            .tracking(0.9)
            .foregroundStyle(color)
            .lineLimit(1)
    }
}

/// A block with a title in a side column.
struct Panel<Content: View, Accessory: View>: View {
    var title: String
    @ViewBuilder var accessory: Accessory
    @ViewBuilder var content: Content

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 6) {
                Eyebrow(text: title)
                Spacer(minLength: 4)
                accessory
            }
            content
        }
        .padding(10)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(Theme.panel, in: RoundedRectangle(cornerRadius: 6))
        .overlay(RoundedRectangle(cornerRadius: 6).stroke(Theme.border, lineWidth: 1))
    }
}

extension Panel where Accessory == EmptyView {
    init(title: String, @ViewBuilder content: () -> Content) {
        self.init(title: title, accessory: { EmptyView() }, content: content)
    }
}

struct Rule: View {
    var vertical = true

    var body: some View {
        Rectangle().fill(Theme.border).frame(width: vertical ? 1 : nil, height: vertical ? nil : 1)
    }
}

struct ToolButtonStyle: ButtonStyle {
    var active = false
    var tint: Color = Theme.accent

    func makeBody(configuration: Configuration) -> some View {
        ToolButtonBody(configuration: configuration, active: active, tint: tint)
    }
}

private struct ToolButtonBody: View {
    let configuration: ButtonStyleConfiguration
    let active: Bool
    let tint: Color
    @Environment(\.isEnabled) private var enabled

    var body: some View {
        configuration.label
            .labelStyle(.titleAndIcon)
            .font(Fonts.ui(11.5, .medium))
            .foregroundStyle(active ? Theme.background : Theme.text)
            .padding(.horizontal, 9)
            .frame(height: 24)
            .background(RoundedRectangle(cornerRadius: 5).fill(active ? tint : (configuration.isPressed ? Theme.controlPressed : Theme.control)))
            .overlay(RoundedRectangle(cornerRadius: 5).stroke(active ? tint : Theme.border, lineWidth: 1))
            .contentShape(Rectangle())
            .opacity(enabled ? 1 : 0.4)
    }
}

struct SegmentItem: Identifiable, Hashable {
    var id: String
    var title: String
    var symbol: String?
    var enabled = true
}

/// A row of joined buttons with one selected. It uses only SwiftUI, so it looks the same in the app and in snapshots.
struct Segmented: View {
    var items: [SegmentItem]
    var selected: String?
    var identifier: String
    var tint: Color = Theme.accent
    var choose: (String) -> Void

    var body: some View {
        HStack(spacing: 0) {
            ForEach(Array(items.enumerated()), id: \.element.id) { index, item in
                if index > 0 { Rectangle().fill(Theme.border).frame(width: 1, height: 24) }
                Button { choose(item.id) } label: {
                    HStack(spacing: 4) {
                        if let symbol = item.symbol { Image(systemName: symbol).font(.system(size: 10.5, weight: .semibold)) }
                        if !item.title.isEmpty { Text(item.title) }
                    }
                    .font(Fonts.ui(11.5, .medium))
                    .foregroundStyle(item.id == selected ? Theme.background : Theme.text)
                    .padding(.horizontal, 9)
                    .frame(minWidth: 26)
                    .frame(height: 24)
                    .background(item.id == selected ? tint : Color.clear)
                    .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .disabled(!item.enabled)
                .opacity(item.enabled ? 1 : 0.4)
                .accessibilityIdentifier("\(identifier)-\(item.id)")
            }
        }
        .background(Theme.control)
        .clipShape(RoundedRectangle(cornerRadius: 5))
        .overlay(RoundedRectangle(cornerRadius: 5).stroke(Theme.border, lineWidth: 1))
        .fixedSize()
    }
}

/// A pop-up menu. In the app it is a native macOS menu. Snapshots can't draw native controls, so there it is a box
/// showing the current value.
struct Dropdown: View {
    var title: String
    var items: [SegmentItem]
    var selected: String?
    var live: Bool
    var identifier: String
    var width: CGFloat
    var choose: (String) -> Void

    var body: some View {
        if live {
            Picker("", selection: Binding(get: { selected ?? "" }, set: { choose($0) })) {
                if selected == nil || !items.contains(where: { $0.id == selected }) { Text(title).tag(selected ?? "") }
                ForEach(items) { item in Text(item.title).tag(item.id) }
            }
            .labelsHidden()
            .pickerStyle(.menu)
            .controlSize(.small)
            .fixedSize()
            .frame(width: width, alignment: .leading)
            .accessibilityIdentifier(identifier)
        } else {
            HStack(spacing: 6) {
                Text(title).lineLimit(1)
                Spacer(minLength: 4)
                Image(systemName: "chevron.up.chevron.down").font(.system(size: 8, weight: .bold)).foregroundStyle(Theme.muted)
            }
            .font(Fonts.ui(11.5))
            .foregroundStyle(Theme.text)
            .padding(.horizontal, 8)
            .frame(width: width, height: 22)
            .background(Theme.control, in: RoundedRectangle(cornerRadius: 5))
            .overlay(RoundedRectangle(cornerRadius: 5).stroke(Theme.border, lineWidth: 1))
        }
    }
}

/// A text field in the app's style. In snapshots, just its text.
struct FieldBox: View {
    var text: String
    var live: Bool
    var identifier: String
    var width: CGFloat
    var monospaced = true
    var submit: (String) -> Void
    @State private var draft = ""
    @FocusState private var focused: Bool

    var body: some View {
        Group {
            if live {
                TextField("", text: $draft)
                    .textFieldStyle(.plain)
                    .focused($focused)
                    .onSubmit { submit(draft) }
                    .onAppear { draft = text }
                    .onChange(of: text) { _, value in if !focused { draft = value } }
                    .onChange(of: focused) { _, value in if !value && draft != text { submit(draft) } }
                    .accessibilityIdentifier(identifier)
            } else {
                Text(text).lineLimit(1).frame(maxWidth: .infinity, alignment: .leading)
            }
        }
        .font(monospaced ? Fonts.mono(11.5) : Fonts.ui(11.5))
        .foregroundStyle(Theme.text)
        .padding(.horizontal, 7)
        .frame(width: width, height: 22)
        .background(Theme.background, in: RoundedRectangle(cornerRadius: 5))
        .overlay(RoundedRectangle(cornerRadius: 5).stroke(focused ? Theme.accent : Theme.border, lineWidth: 1))
    }
}

/// A timeline bar with a track, the part already played, markers such as the goal, and a knob. Drag anywhere to jump.
struct Timeline: View {
    var time: Double
    var duration: Double
    var markers: [Double] = []
    var seek: (Double, Bool) -> Void

    var body: some View {
        GeometryReader { geometry in
            let width = max(1, geometry.size.width - 12)
            let fraction = duration > 0 ? min(1, max(0, time / duration)) : 0
            ZStack(alignment: .leading) {
                Capsule().fill(Theme.control).frame(width: width, height: 4).offset(x: 6)
                Capsule().fill(Theme.accent).frame(width: width * fraction, height: 4).offset(x: 6)
                ForEach(markers.filter { duration > 0 && $0 >= 0 && $0 <= duration }, id: \.self) { marker in
                    Rectangle().fill(Theme.good).frame(width: 2, height: 12).offset(x: 6 + width * marker / duration - 1)
                }
                Circle().fill(Theme.text).frame(width: 12, height: 12).offset(x: width * fraction)
            }
            .frame(maxHeight: .infinity)
            .contentShape(Rectangle())
            .gesture(DragGesture(minimumDistance: 0)
                .onChanged { value in seek(fractionAt(value.location.x, width) * duration, false) }
                .onEnded { value in seek(fractionAt(value.location.x, width) * duration, true) })
        }
        .frame(height: 20)
        .accessibilityElement()
        .accessibilityIdentifier("timeline")
        .accessibilityValue(String(format: "%.2f", time))
    }

    private func fractionAt(_ x: CGFloat, _ width: CGFloat) -> Double {
        min(1, max(0, Double((x - 6) / width)))
    }
}

/// Lays out 4:3 camera tiles using the number of columns that makes them largest, such as 2x2 for four or 3+2 for five.
enum TileLayout {
    static func columns(_ count: Int, in size: CGSize, gap: CGFloat) -> Int {
        guard count > 1 else { return 1 }
        var best = 1
        var bestWidth: CGFloat = 0
        for columns in 1...count {
            let width = tileWidth(count, columns: columns, in: size, gap: gap)
            if width > bestWidth + 0.5 {
                best = columns
                bestWidth = width
            }
        }
        return best
    }

    static func tileWidth(_ count: Int, columns: Int, in size: CGSize, gap: CGFloat) -> CGFloat {
        let rows = max(1, (count + columns - 1) / columns)
        let width = min((size.width - gap * CGFloat(columns - 1)) / CGFloat(columns),
                        (size.height - gap * CGFloat(rows - 1)) / CGFloat(rows) * 4 / 3)
        return max(0, width)
    }
}

extension View {
    /// Fills exactly the space offered, aligned to the top, and cuts off anything that doesn't fit. Snapshots need this
    /// because they have no scroll views, and a frame with only a maximum size would grow to fit a taller child.
    func topClipped() -> some View {
        frame(minWidth: 0, maxWidth: .infinity, minHeight: 0, maxHeight: .infinity, alignment: .top).clipped()
    }
}

extension CGRect {
    init(center: CGPoint, radius: CGFloat) {
        self.init(x: center.x - radius, y: center.y - radius, width: radius * 2, height: radius * 2)
    }
}

enum TimeText {
    /// 83.4 -> "1:23.4".
    static func format(_ seconds: Double) -> String {
        let value = max(0, seconds)
        let minutes = Int(value) / 60
        return String(format: "%d:%04.1f", minutes, value - Double(minutes * 60))
    }
}
