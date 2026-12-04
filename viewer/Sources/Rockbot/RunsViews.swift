import AVFoundation
import Charts
import SwiftUI
import RockbotKit

struct RunsScreenState {
    var root: URL
    var runs: [RunInfo]
    var scanned: Bool
    var selected: [String]
    var focused: String?
    var data: [String: RunData]
    var colors: [String: Color]
    var tab: RunsTab
    var smoothing: Double
    var logScale: Bool
    var playing: MediaEntry?
    var thumbnails: [URL: CGImage]

    var grid: MediaGrid { MediaGrid(focused.flatMap { data[$0]?.media } ?? []) }
}

struct RunsActions {
    var toggle: @MainActor (String) -> Void = { _ in }
    var focus: @MainActor (String) -> Void = { _ in }
    var setTab: @MainActor (RunsTab) -> Void = { _ in }
    var setSmoothing: @MainActor (Double) -> Void = { _ in }
    var toggleLog: @MainActor () -> Void = {}
    var open: @MainActor (MediaEntry) -> Void = { _ in }
    var close: @MainActor () -> Void = {}
    var step: @MainActor (Int) -> Void = { _ in }
    var thumbnail: @MainActor (MediaEntry) -> Void = { _ in }
}

struct RunsScreen: View {
    var state: RunsScreenState
    var player: AVPlayer?
    var actions: RunsActions
    var live: Bool

    var body: some View {
        HStack(spacing: 0) {
            RunList(state: state, actions: actions, live: live)
                .frame(width: 250)
            Rule()
            VStack(spacing: 0) {
                RunsBar(state: state, actions: actions)
                Rule(vertical: false)
                switch state.tab {
                case .charts: ChartsView(state: state, live: live)
                case .media: MediaView(state: state, actions: actions, live: live)
                case .summary: SummaryView(state: state, live: live)
                }
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .top)
            .overlay {
                if let entry = state.playing {
                    MediaOverlay(entry: entry, player: player, image: state.thumbnails[entry.url],
                                 hasPrevious: state.grid.neighbor(of: entry, offset: -1) != nil,
                                 hasNext: state.grid.neighbor(of: entry, offset: 1) != nil, live: live, actions: actions)
                }
            }
        }
    }
}

struct RunList: View {
    var state: RunsScreenState
    var actions: RunsActions
    var live: Bool

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            HStack {
                Eyebrow(text: "runs")
                Spacer()
                Text("\(state.runs.count)").font(Fonts.mono(10)).foregroundStyle(Theme.faint)
            }
            .padding(.horizontal, 12)
            .frame(height: 34)
            Rule(vertical: false)
            if state.runs.isEmpty {
                VStack(alignment: .leading, spacing: 6) {
                    Text(state.scanned ? "No runs" : "Reading…").font(Fonts.ui(12)).foregroundStyle(Theme.muted)
                    Text(Workspace.display(Workspace.runs(state.root))).font(Fonts.mono(10)).foregroundStyle(Theme.faint).lineLimit(2)
                }
                .padding(12)
                Spacer()
            } else if live {
                ScrollView { rows }
            } else {
                rows.topClipped()
            }
        }
        .background(Theme.panel)
    }

    private var rows: some View {
        LazyVStack(alignment: .leading, spacing: 0) {
            ForEach(state.runs) { run in
                RunRow(run: run, selected: state.selected.contains(run.name), focused: run.name == state.focused,
                       color: state.colors[run.name] ?? Theme.accent) { actions.toggle(run.name) }
            }
        }
        .padding(.vertical, 6)
    }
}

struct RunRow: View {
    var run: RunInfo
    var selected: Bool
    var focused: Bool
    var color: Color
    var action: () -> Void

    var body: some View {
        Button(action: action) {
            HStack(spacing: 10) {
                RoundedRectangle(cornerRadius: 2)
                    .fill(selected ? color : Color.clear)
                    .frame(width: 10, height: 10)
                    .overlay(RoundedRectangle(cornerRadius: 2).stroke(selected ? color : Theme.faint, lineWidth: 1))
                VStack(alignment: .leading, spacing: 2) {
                    Text(run.name).font(Fonts.mono(12)).foregroundStyle(selected ? Theme.text : Theme.muted).lineLimit(1)
                    HStack(spacing: 6) {
                        if run.status == "running" { Circle().fill(Theme.good).frame(width: 5, height: 5) }
                        Text(run.status ?? "—").foregroundStyle(run.status == "running" ? Theme.good : Theme.faint)
                        if let step = run.lastStep { Text("step \(step)").foregroundStyle(Theme.faint) }
                    }
                    .font(Fonts.mono(10))
                }
                Spacer(minLength: 0)
            }
            .padding(.horizontal, 12)
            .frame(height: 40)
            .background(focused && selected ? Theme.accent.opacity(0.1) : Color.clear)
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .accessibilityIdentifier("run-\(run.name)")
    }
}

struct RunsBar: View {
    var state: RunsScreenState
    var actions: RunsActions

    var body: some View {
        HStack(spacing: 10) {
            Segmented(items: RunsTab.allCases.map { SegmentItem(id: $0.rawValue, title: $0.title) }, selected: state.tab.rawValue,
                      identifier: "tab") { id in actions.setTab(RunsTab(rawValue: id) ?? .charts) }
            Spacer()
            switch state.tab {
            case .charts:
                Eyebrow(text: "smooth")
                Segmented(items: [0, 0.6, 0.9, 0.99].map { SegmentItem(id: Format.number($0), title: $0 == 0 ? "0" : Format.number($0).replacingOccurrences(of: "0.", with: ".")) },
                          selected: Format.number(state.smoothing), identifier: "smooth") { id in actions.setSmoothing(Double(id) ?? 0) }
                Button(action: actions.toggleLog) { Text("Log") }
                    .buttonStyle(ToolButtonStyle(active: state.logScale))
                    .accessibilityIdentifier("log")
            case .media:
                if state.selected.count > 1 {
                    Segmented(items: state.selected.map { SegmentItem(id: $0, title: $0) }, selected: state.focused, identifier: "media-run",
                              tint: state.focused.flatMap { state.colors[$0] } ?? Theme.accent) { actions.focus($0) }
                }
            case .summary:
                EmptyView()
            }
        }
        .padding(.horizontal, 12)
        .frame(height: 42)
        .background(Theme.panel)
    }
}

struct ChartSeries: Identifiable {
    var run: String
    var color: Color
    var points: [MetricPoint]
    var raw: [MetricPoint]
    var latest: Double

    var id: String { run }
}

/// Every metric of the selected runs: one chart per key, grouped by prefix, with each run drawn in its own color.
struct ChartsView: View {
    var state: RunsScreenState
    var live: Bool

    var body: some View {
        let groups = Metrics.groups(state.selected.flatMap { state.data[$0].map { Array($0.metrics.keys) } ?? [] })
        if groups.isEmpty {
            Text(state.selected.isEmpty ? "No run selected" : "No metrics")
                .font(Fonts.ui(12))
                .foregroundStyle(Theme.muted)
                .frame(maxWidth: .infinity, maxHeight: .infinity)
        } else if live {
            ScrollView { content(groups) }
        } else {
            content(groups).topClipped()
        }
    }

    private func content(_ groups: [MetricGroup]) -> some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack(spacing: 14) {
                ForEach(state.selected, id: \.self) { name in
                    HStack(spacing: 5) {
                        RoundedRectangle(cornerRadius: 1).fill(state.colors[name] ?? Theme.accent).frame(width: 14, height: 3)
                        Text(name).font(Fonts.mono(11)).foregroundStyle(Theme.text)
                    }
                }
            }
            ForEach(groups) { group in
                Eyebrow(text: group.title, color: Theme.text).padding(.top, 4)
                LazyVGrid(columns: [GridItem(.adaptive(minimum: 300), spacing: 10)], spacing: 10) {
                    ForEach(group.keys, id: \.self) { key in
                        MetricCard(key: key, series: series(key), logScale: state.logScale)
                    }
                }
            }
        }
        .padding(12)
    }

    private func series(_ key: String) -> [ChartSeries] {
        state.selected.compactMap { name in
            guard let points = state.data[name]?.metrics[key], let last = points.last else { return nil }
            var shown = Metrics.downsample(Metrics.smooth(points, weight: state.smoothing), limit: 300)
            var raw = state.smoothing > 0 ? Metrics.downsample(points, limit: 300) : []
            if state.logScale {
                shown = shown.filter { $0.value > 0 }
                raw = raw.filter { $0.value > 0 }
            }
            return ChartSeries(run: name, color: state.colors[name] ?? Theme.accent, points: shown, raw: raw, latest: last.value)
        }
    }
}

struct MetricCard: View {
    var key: String
    var series: [ChartSeries]
    var logScale: Bool
    @State private var hover: Double?

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 8) {
                Text(Metrics.shortName(key)).font(Fonts.mono(11.5, .semibold)).foregroundStyle(Theme.text).lineLimit(1)
                Spacer(minLength: 4)
                if let hover { Text("@\(Int(hover.rounded()))").font(Fonts.mono(10)).foregroundStyle(Theme.faint) }
                ForEach(series) { line in
                    Text(Format.number(value(line, at: hover) ?? line.latest)).font(Fonts.mono(10.5)).foregroundStyle(line.color)
                }
            }
            Chart {
                ForEach(series) { line in
                    ForEach(Array(line.raw.enumerated()), id: \.offset) { _, point in
                        LineMark(x: .value("step", point.step), y: .value("value", point.value), series: .value("run", line.run + " raw"))
                            .foregroundStyle(line.color.opacity(0.22))
                            .lineStyle(StrokeStyle(lineWidth: 1))
                    }
                    ForEach(Array(line.points.enumerated()), id: \.offset) { _, point in
                        LineMark(x: .value("step", point.step), y: .value("value", point.value), series: .value("run", line.run))
                            .foregroundStyle(line.color)
                            .lineStyle(StrokeStyle(lineWidth: 1.5))
                    }
                    if line.points.count <= 30 {
                        ForEach(Array(line.points.enumerated()), id: \.offset) { _, point in
                            PointMark(x: .value("step", point.step), y: .value("value", point.value))
                                .foregroundStyle(line.color)
                                .symbolSize(14)
                        }
                    }
                }
                if let hover {
                    RuleMark(x: .value("step", hover)).foregroundStyle(Theme.faint).lineStyle(StrokeStyle(lineWidth: 1))
                }
            }
            .chartLegend(.hidden)
            .chartYScale(domain: Metrics.domain(series.flatMap { $0.points + $0.raw }.map(\.value), log: logScale),
                         type: logScale ? .log : .linear)
            .chartXAxis {
                AxisMarks(values: .automatic(desiredCount: 4)) { _ in
                    AxisGridLine(stroke: StrokeStyle(lineWidth: 0.5)).foregroundStyle(Theme.border)
                    AxisValueLabel().font(Fonts.mono(9)).foregroundStyle(Theme.faint)
                }
            }
            .chartYAxis {
                AxisMarks(position: .leading, values: .automatic(desiredCount: 4)) { _ in
                    AxisGridLine(stroke: StrokeStyle(lineWidth: 0.5)).foregroundStyle(Theme.border)
                    AxisValueLabel().font(Fonts.mono(9)).foregroundStyle(Theme.faint)
                }
            }
            .chartOverlay { proxy in
                GeometryReader { geometry in
                    Rectangle().fill(Color.clear).contentShape(Rectangle())
                        .onContinuousHover { phase in
                            switch phase {
                            case .active(let location):
                                guard let plot = proxy.plotFrame else { return }
                                hover = proxy.value(atX: location.x - geometry[plot].origin.x, as: Double.self)
                            case .ended:
                                hover = nil
                            }
                        }
                }
            }
            .frame(height: 140)
        }
        .padding(10)
        .background(Theme.panel, in: RoundedRectangle(cornerRadius: 6))
        .overlay(RoundedRectangle(cornerRadius: 6).stroke(Theme.border, lineWidth: 1))
        .accessibilityIdentifier("chart-\(key)")
    }

    /// The value at the point nearest the step under the mouse.
    private func value(_ line: ChartSeries, at step: Double?) -> Double? {
        guard let step, !line.points.isEmpty else { return nil }
        var best = line.points[0]
        for point in line.points where abs(point.step - step) < abs(best.step - step) { best = point }
        return best.value
    }
}

/// media.jsonl as a table, with one row per step and one column per key. Reading down a column, you can watch the
/// same episode setup improve over training.
struct MediaView: View {
    var state: RunsScreenState
    var actions: RunsActions
    var live: Bool

    private let stepWidth: CGFloat = 60
    private let gap: CGFloat = 8

    var body: some View {
        let grid = state.grid
        if grid.keys.isEmpty {
            Text(state.focused == nil ? "No run selected" : "No media")
                .font(Fonts.ui(12))
                .foregroundStyle(Theme.muted)
                .frame(maxWidth: .infinity, maxHeight: .infinity)
        } else {
            GeometryReader { geometry in
                let columns = CGFloat(grid.keys.count)
                let cellWidth = max(120, min(260, (geometry.size.width - 24 - stepWidth - gap * columns) / columns))
                if live {
                    // A scroll view on both axes would center a small table, so pin it to the top left.
                    ScrollView([.vertical, .horizontal]) {
                        table(grid, cellWidth: cellWidth)
                            .frame(minWidth: geometry.size.width, minHeight: geometry.size.height, alignment: .topLeading)
                    }
                } else {
                    table(grid, cellWidth: cellWidth)
                }
            }
        }
    }

    /// The aspect ratio (width / height) of a column's media, taken from its first loaded thumbnail. It is 4:3 until one loads.
    private func aspect(_ grid: MediaGrid, _ key: String) -> CGFloat {
        for step in grid.steps {
            if let entry = grid.entry(step: step, key: key), let image = state.thumbnails[entry.url], image.height > 0 {
                return min(3, max(0.75, CGFloat(image.width) / CGFloat(image.height)))
            }
        }
        return 4 / 3
    }

    private func table(_ grid: MediaGrid, cellWidth: CGFloat) -> some View {
        LazyVStack(alignment: .leading, spacing: gap) {
            HStack(spacing: gap) {
                Eyebrow(text: "step").frame(width: stepWidth, alignment: .leading)
                ForEach(grid.keys, id: \.self) { key in
                    Text(grid.label(key)).font(Fonts.mono(11, .semibold)).foregroundStyle(Theme.text).lineLimit(1)
                        .truncationMode(.head)
                        .frame(width: cellWidth, alignment: .leading)
                }
            }
            ForEach(grid.steps, id: \.self) { step in
                HStack(alignment: .top, spacing: gap) {
                    Text("\(step)").font(Fonts.mono(11)).foregroundStyle(Theme.muted).frame(width: stepWidth, alignment: .leading)
                        .padding(.top, 4)
                    ForEach(grid.keys, id: \.self) { key in
                        if let entry = grid.entry(step: step, key: key) {
                            MediaCell(entry: entry, image: state.thumbnails[entry.url], width: cellWidth, aspect: aspect(grid, key), live: live,
                                      open: { actions.open(entry) }, request: { actions.thumbnail(entry) })
                        } else {
                            RoundedRectangle(cornerRadius: 4)
                                .stroke(Theme.border, style: StrokeStyle(lineWidth: 1, dash: [3, 3]))
                                .frame(width: cellWidth, height: cellWidth / aspect(grid, key))
                                .padding(.bottom, 17)
                        }
                    }
                }
            }
        }
        .padding(12)
    }
}

struct MediaCell: View {
    var entry: MediaEntry
    var image: CGImage?
    var width: CGFloat
    var aspect: CGFloat = 4 / 3
    var live: Bool
    var open: () -> Void
    var request: () -> Void

    var body: some View {
        Button(action: open) {
            VStack(alignment: .leading, spacing: 3) {
                thumbnail
                Text(entry.caption.isEmpty ? " " : entry.caption)
                    .font(Fonts.mono(10))
                    .foregroundStyle(Theme.muted)
                    .lineLimit(1)
                    .frame(width: width, alignment: .leading)
            }
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .accessibilityIdentifier("media-\(entry.key)-\(entry.step)")
        .onAppear { if live { request() } }
    }

    private var thumbnail: some View {
        ZStack {
            Color.black
            if let image {
                Image(decorative: image, scale: 1).resizable().aspectRatio(contentMode: .fit)
            } else {
                Image(systemName: entry.kind == .video ? "film" : "photo").font(.system(size: 16, weight: .light)).foregroundStyle(Theme.faint)
            }
        }
        .frame(width: width, height: width / aspect)
        .overlay(alignment: .bottomLeading) {
            if entry.kind == .video {
                Image(systemName: "play.fill")
                    .font(.system(size: 8))
                    .foregroundStyle(Theme.text)
                    .frame(width: 18, height: 18)
                    .background(.black.opacity(0.6), in: Circle())
                    .padding(5)
            }
        }
        .clipShape(RoundedRectangle(cornerRadius: 4))
        .overlay(RoundedRectangle(cornerRadius: 4).stroke(Theme.border, lineWidth: 1))
    }
}

struct MediaOverlay: View {
    var entry: MediaEntry
    var player: AVPlayer?
    var image: CGImage?
    var hasPrevious: Bool
    var hasNext: Bool
    var live: Bool
    var actions: RunsActions

    var body: some View {
        ZStack {
            Color.black.opacity(0.72)
                .contentShape(Rectangle())
                .onTapGesture { actions.close() }
            VStack(alignment: .leading, spacing: 10) {
                HStack(spacing: 10) {
                    Text(entry.key).font(Fonts.mono(12, .semibold)).foregroundStyle(Theme.text)
                    Text("step \(entry.step)").font(Fonts.mono(11)).foregroundStyle(Theme.muted)
                    if !entry.caption.isEmpty { Text(entry.caption).font(Fonts.ui(11)).foregroundStyle(Theme.muted).lineLimit(1) }
                    Spacer()
                    Button { actions.step(-1) } label: { Image(systemName: "chevron.up") }
                        .buttonStyle(ToolButtonStyle())
                        .disabled(!hasPrevious)
                        .accessibilityIdentifier("media-previous")
                    Button { actions.step(1) } label: { Image(systemName: "chevron.down") }
                        .buttonStyle(ToolButtonStyle())
                        .disabled(!hasNext)
                        .accessibilityIdentifier("media-next")
                    Button(action: actions.close) { Image(systemName: "xmark") }
                        .buttonStyle(ToolButtonStyle())
                        .accessibilityIdentifier("media-close")
                }
                ZStack {
                    Color.black
                    if live, let player {
                        PlayerLayerView(player: player)
                    } else if live {
                        AnimatedImageView(url: entry.url)
                    } else if let image {
                        Image(decorative: image, scale: 1).resizable().aspectRatio(contentMode: .fit)
                    }
                }
                .aspectRatio(image.map { CGFloat($0.width) / CGFloat(max(1, $0.height)) } ?? 4 / 3, contentMode: .fit)
                .clipShape(RoundedRectangle(cornerRadius: 4))
            }
            .padding(14)
            .frame(maxWidth: 900)
            .background(Theme.panel, in: RoundedRectangle(cornerRadius: 8))
            .overlay(RoundedRectangle(cornerRadius: 8).stroke(Theme.border, lineWidth: 1))
            .padding(28)
        }
    }
}

/// Shows summary.json and config.json of the selected runs side by side.
struct SummaryView: View {
    var state: RunsScreenState
    var live: Bool

    var body: some View {
        let names = state.selected.filter { state.data[$0] != nil }
        if names.isEmpty {
            Text("No run selected")
                .font(Fonts.ui(12))
                .foregroundStyle(Theme.muted)
                .frame(maxWidth: .infinity, maxHeight: .infinity)
        } else if live {
            ScrollView { content(names) }
        } else {
            content(names).topClipped()
        }
    }

    private func content(_ names: [String]) -> some View {
        let summary = names.map { state.data[$0]!.summary }
        let config = names.map { state.data[$0]!.config }
        return Grid(alignment: .leading, horizontalSpacing: 22, verticalSpacing: 5) {
            header("summary", names: names)
            rows(summary)
            GridRow { Color.clear.frame(width: 0, height: 14) }
            header("config", names: names)
            rows(config)
        }
        .padding(14)
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    @ViewBuilder private func header(_ title: String, names: [String]) -> some View {
        GridRow {
            Eyebrow(text: title, color: Theme.text)
            ForEach(names, id: \.self) { name in
                Text(name).font(Fonts.mono(11, .semibold)).foregroundStyle(state.colors[name] ?? Theme.text)
            }
        }
        Rule(vertical: false).gridCellUnsizedAxes(.horizontal)
    }

    private func rows(_ rows: [[InfoRow]]) -> some View {
        ForEach(SummaryView.labels(rows), id: \.self) { label in
            GridRow {
                Text(label).font(Fonts.mono(11)).foregroundStyle(Theme.muted).lineLimit(1)
                ForEach(Array(rows.enumerated()), id: \.offset) { _, list in
                    Text(list.first { $0.label == label }?.value ?? "—")
                        .font(Fonts.mono(11))
                        .foregroundStyle(Theme.text)
                        .lineLimit(1)
                        .truncationMode(.middle)
                        .frame(maxWidth: 260, alignment: .leading)
                }
            }
        }
    }

    /// Every label from any run: the first run's labels in order, then any new ones from the other runs.
    static func labels(_ rows: [[InfoRow]]) -> [String] {
        var labels: [String] = []
        for list in rows {
            for row in list where !labels.contains(row.label) { labels.append(row.label) }
        }
        return labels
    }
}
