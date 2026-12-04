"""Build a dashboard for one or more runs as a single HTML file.

uv run python -m rockbot_core.runlog.dashboard runs/flow-v1 [runs/mse-v1 ...] [--out file.html]

The page needs no network and opens straight from disk. It shows the run's config, a line chart for each group of metrics with the training step on the x axis, and a grid of images and videos with one row per step and one column per media key. Reading down a column, you can watch one episode improve over training.

A metric's group is the last part of its key, so train/loss and val/loss share a chart. With several runs, each run gets its own color and each key gets its own chart with all runs on it. Rates and fractions are drawn from 0 to 1. Positive values that range over more than a factor of twenty use a log scale.
"""

import argparse
import html
import json
import math
import os
from pathlib import Path
from urllib.parse import quote

from rockbot_core.runlog.run import RESERVED_SUMMARY_KEYS, read_json, read_jsonl

SERIES_SLOTS = 8
WIDTH = 480
HEIGHT = 250
LEFT = 58
RIGHT = WIDTH - 16
TOP = 12
BOTTOM = HEIGHT - 34


def load_run(path):
    path = Path(path)
    return {
        "name": path.name,
        "path": path,
        "config": read_json(path / "config.json"),
        "summary": read_json(path / "summary.json"),
        "metrics": read_jsonl(path / "metrics.jsonl"),
        "media": read_jsonl(path / "media.jsonl"),
    }


def metric_series(rows):
    """Collect every numeric metric as {key: [(step, value), ...]}, with keys in the order they first appear."""
    series = {}
    for row in rows:
        for key, value in row.items():
            if key in ("step", "wall_time") or not isinstance(value, (int, float)):
                continue
            series.setdefault(key, []).append((row["step"], float(value)))
    for points in series.values():
        points.sort()
    return series


def group_of(key):
    return key.rsplit("/", 1)[-1]


def chart_specs(runs):
    """Describe each chart as (group, title, lines), where lines is a list of (label, color slot, points)."""
    run_series = [metric_series(run["metrics"]) for run in runs]
    keys = []
    for series in run_series:
        keys += [key for key in series if key not in keys]
    groups = {}
    for key in keys:
        groups.setdefault(group_of(key), []).append(key)

    specs = []
    for group, group_keys in groups.items():
        if len(runs) == 1:
            for start in range(0, len(group_keys), SERIES_SLOTS):
                part = group_keys[start : start + SERIES_SLOTS]
                title = part[0] if len(part) == 1 else group
                specs.append(
                    (
                        group,
                        title,
                        [(key, slot, run_series[0][key]) for slot, key in enumerate(part)],
                    )
                )
        else:
            for key in group_keys:
                lines = [
                    (run["name"], slot, series[key])
                    for slot, (run, series) in enumerate(zip(runs, run_series))
                    if key in series
                ]
                specs.append((group, key, lines))
    return specs


def nice_ticks(low, high, count=5):
    """Pick round tick values that cover low to high, with about count gaps between them."""
    if high <= low:
        high = low + 1.0
    raw = (high - low) / count
    magnitude = 10 ** math.floor(math.log10(raw))
    for factor in (1, 2, 2.5, 5, 10):
        step = factor * magnitude
        if (high - low) / step <= count:
            break
    first = math.floor(low / step + 1e-9) * step
    ticks = [first]
    while ticks[-1] < high - 1e-9 * step:
        ticks.append(first + len(ticks) * step)
    return [round(tick, 12) for tick in ticks]


def log_ticks(low, high):
    """Pick log-scale ticks between 10**low and 10**high: powers of ten, plus 2 and 5 times them when the range is short."""
    factors = (1, 2, 5) if high - low < 2 else (1,)
    ticks = []
    for exponent in range(math.floor(low), math.ceil(high) + 1):
        for factor in factors:
            value = factor * 10.0**exponent
            if low <= math.log10(value) <= high:
                ticks.append(value)
    return ticks


def format_number(value, compact=True):
    """Format a number as a short label like 12K for axes and legends. With compact=False, keep every digit, for tables."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, bool):
        return str(value).lower()
    if compact and abs(value) >= 1e6:
        return f"{value / 1e6:.3g}M"
    if compact and abs(value) >= 1e4:
        return f"{value / 1e3:.3g}K"
    if float(value).is_integer():
        return f"{int(value):,}"
    return f"{value:.4g}"


def line_chart(title, lines):
    points = [point for _, _, line in lines for point in line]
    steps = [step for step, _ in points]
    values = [value for _, value in points]
    x_low, x_high = min(0, min(steps)), max(steps)
    if x_high == x_low:
        x_high = x_low + 1

    rates = group_of(title).endswith(("rate", "fraction")) and 0 <= min(values) and max(values) <= 1
    log_scale = not rates and min(values) > 0 and max(values) / min(values) >= 20
    if log_scale:
        y_low, y_high = math.log10(min(values)), math.log10(max(values))
        padding = 0.05 * (y_high - y_low)
        y_low, y_high = y_low - padding, y_high + padding
        y_ticks = log_ticks(y_low, y_high)
    else:
        low, high = (0.0, 1.0) if rates else (min(values), max(values))
        if low == high:
            low, high = min(0.0, low), max(0.0, high)
        y_ticks = nice_ticks(low, high)
        y_low, y_high = y_ticks[0], y_ticks[-1]

    def x_pixel(step):
        return LEFT + (step - x_low) / (x_high - x_low) * (RIGHT - LEFT)

    def y_pixel(value):
        position = math.log10(value) if log_scale else value
        return BOTTOM - (position - y_low) / (y_high - y_low) * (BOTTOM - TOP)

    parts = [
        (
            f'<svg viewBox="0 0 {WIDTH} {HEIGHT}" class="plot" tabindex="0" role="img" '
            f'aria-label="{html.escape(title)}, step on the x axis">'
        )
    ]
    for tick in y_ticks:
        y = y_pixel(tick)
        parts.append(f'<line class="grid" x1="{LEFT}" x2="{RIGHT}" y1="{y:.1f}" y2="{y:.1f}"/>')
        parts.append(
            f'<text class="tick" x="{LEFT - 8}" y="{y:.1f}" text-anchor="end" '
            f'dominant-baseline="middle">{format_number(tick)}</text>'
        )
    for tick in nice_ticks(x_low, x_high):
        if x_low <= tick <= x_high:
            parts.append(
                f'<text class="tick" x="{x_pixel(tick):.1f}" y="{BOTTOM + 18}" '
                f'text-anchor="middle">{format_number(tick)}</text>'
            )
    parts.append(f'<line class="axis" x1="{LEFT}" x2="{RIGHT}" y1="{BOTTOM}" y2="{BOTTOM}"/>')
    parts.append(
        f'<text class="axis-title" x="{RIGHT}" y="{HEIGHT - 2}" text-anchor="end">step</text>'
    )
    if log_scale:
        parts.append(
            f'<text class="axis-title" x="4" y="{TOP + 4}" dominant-baseline="hanging">log</text>'
        )
    for label, slot, line in lines:
        coordinates = " ".join(f"{x_pixel(step):.1f},{y_pixel(value):.1f}" for step, value in line)
        if len(line) > 1:
            parts.append(f'<polyline class="series s{slot}" points="{coordinates}"/>')
        step, value = line[-1]
        parts.append(
            f'<circle class="dot s{slot}" cx="{x_pixel(step):.1f}" cy="{y_pixel(value):.1f}" r="4"/>'
        )
    parts.append(
        f'<line class="crosshair" x1="0" x2="0" y1="{TOP}" y2="{BOTTOM}" visibility="hidden"/>'
    )
    parts.append("</svg>")

    all_steps = sorted(set(steps))
    lookups = [dict(line) for _, _, line in lines]
    rows = [[step] + [lookup.get(step) for lookup in lookups] for step in all_steps]
    data = {
        "x0": x_low,
        "x1": x_high,
        "left": LEFT,
        "right": RIGHT,
        "width": WIDTH,
        "labels": [label for label, _, _ in lines],
        "slots": [slot for _, slot, _ in lines],
        "rows": rows,
    }

    legend = ""
    if len(lines) > 1:
        keys = "".join(
            f'<span class="key"><svg width="16" height="8"><line class="series s{slot}" x1="1" x2="15" '
            f'y1="4" y2="4"/></svg>{html.escape(label)} <b>{format_number(line[-1][1])}</b></span>'
            for label, slot, line in lines
        )
        legend = f'<div class="legend">{keys}</div>'
        latest = ""
    else:
        step, value = lines[0][2][-1]
        latest = f'<span class="latest"><b>{format_number(value)}</b> at step {format_number(step)}</span>'

    header = "".join(f"<th>{html.escape(label)}</th>" for label, _, _ in lines)
    body = "".join(
        "<tr>" + "".join(f"<td>{format_number(cell, compact=False)}</td>" for cell in row) + "</tr>"
        for row in rows
    )
    table = f"<details><summary>Table</summary><table><tr><th>step</th>{header}</tr>{body}</table></details>"

    script = json.dumps(data).replace("</", "<\\/")
    return (
        f'<figure class="chart"><figcaption><span class="title">{html.escape(title)}</span>{latest}</figcaption>'
        f'{legend}{"".join(parts)}<div class="tip"></div>{table}'
        f'<script type="application/json">{script}</script></figure>'
    )


def media_source(run, item, out_dir):
    relative = os.path.relpath(run["path"].resolve() / item["path"], out_dir.resolve())
    return quote(Path(relative).as_posix())


def media_grid(run, out_dir):
    items = run["media"]
    if not items:
        return ""
    keys = []
    for item in items:
        if item["key"] not in keys:
            keys.append(item["key"])
    steps = sorted({item["step"] for item in items})
    cells = {}
    for item in items:
        cells.setdefault((item["step"], item["key"]), []).append(item)

    header = "".join(f"<th>{html.escape(key)}</th>" for key in keys)
    rows = []
    for step in steps:
        row = [f'<th class="step">{format_number(step, compact=False)}</th>']
        for key in keys:
            contents = []
            for item in cells.get((step, key), []):
                source = media_source(run, item, out_dir)
                if item["type"] == "video":
                    contents.append(
                        f'<video src="{source}#t=0.1" muted loop playsinline controls '
                        f'preload="metadata"></video>'
                    )
                else:
                    contents.append(
                        f'<a href="{source}"><img src="{source}" loading="lazy" '
                        f'alt="{html.escape(key)}"></a>'
                    )
                if item.get("caption"):
                    contents.append(f'<div class="caption">{html.escape(item["caption"])}</div>')
            row.append(f"<td>{''.join(contents)}</td>")
        rows.append("<tr>" + "".join(row) + "</tr>")
    return (
        f'<h2>Media: {html.escape(run["name"])}</h2><div class="scroll"><table class="media">'
        f"<tr><th>step</th>{header}</tr>{''.join(rows)}</table></div>"
    )


def comparison_table(runs, field, skip=()):
    keys = []
    for run in runs:
        keys += [key for key in run[field] if key not in keys and key not in skip]
    if not keys:
        return "<p class='empty'>Nothing logged yet.</p>"
    header = "".join(f"<th>{html.escape(run['name'])}</th>" for run in runs)
    rows = []
    for key in keys:
        values = [run[field].get(key) for run in runs]
        text = [
            format_number(value, compact=False)
            if isinstance(value, (int, float, str, type(None)))
            else json.dumps(value)
            for value in values
        ]
        differs = len(runs) > 1 and len(set(text)) > 1
        cells = "".join(f"<td>{html.escape(value)}</td>" for value in text)
        rows.append(
            f"<tr{' class=differs' if differs else ''}><th>{html.escape(key)}</th>{cells}</tr>"
        )
    return f'<table class="kv"><tr><th></th>{header}</tr>{"".join(rows)}</table>'


def render_page(runs, out_dir):
    names = ", ".join(run["name"] for run in runs)
    status = " · ".join(
        f"{run['name']}: {run['summary'].get('status', '?')}, step "
        f"{format_number(run['summary'].get('last_step', 0))}, "
        f"{format_number(round(run['summary'].get('wall_time', 0) / 60, 1))} min"
        for run in runs
    )

    charts = []
    current_group = None
    for group, title, lines in chart_specs(runs):
        if len(runs) > 1 and group != current_group:
            charts.append(f'<h3 class="group">{html.escape(group)}</h3>')
            current_group = group
        charts.append(line_chart(title, lines))

    summary_keys = [key for key in RESERVED_SUMMARY_KEYS if key != "status"]
    summary_runs = [
        {
            "name": run["name"],
            "summary": {
                key: value for key, value in run["summary"].items() if key not in summary_keys
            },
        }
        for run in runs
    ]
    return PAGE.format(
        title=html.escape(names),
        status=html.escape(status),
        charts="".join(charts) or "<p class='empty'>No metrics yet.</p>",
        summary=comparison_table(summary_runs, "summary"),
        config=comparison_table(runs, "config"),
        media="".join(media_grid(run, out_dir) for run in runs),
        script=SCRIPT,
    )


def write_dashboard(run_paths, out=None):
    runs = [load_run(path) for path in run_paths]
    if len(runs) > SERIES_SLOTS:
        raise ValueError(f"at most {SERIES_SLOTS} runs fit on one dashboard")
    if out is None:
        if len(runs) == 1:
            out = runs[0]["path"] / "index.html"
        else:
            out = Path(os.path.commonpath([run["path"].resolve() for run in runs])) / "index.html"
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_page(runs, out.parent))
    return out


SCRIPT = """
function formatValue(value) {
  if (Math.abs(value) >= 1000) return value.toLocaleString(undefined, {maximumFractionDigits: 1});
  return String(Number(value.toPrecision(4)));
}
document.querySelectorAll("figure.chart").forEach(figure => {
  const data = JSON.parse(figure.querySelector("script").textContent);
  const svg = figure.querySelector("svg.plot");
  const crosshair = svg.querySelector(".crosshair");
  const tip = figure.querySelector(".tip");
  let current = -1;
  function nearest(step) {
    let low = 0, high = data.rows.length - 1;
    while (high - low > 1) {
      const middle = (low + high) >> 1;
      if (data.rows[middle][0] < step) low = middle; else high = middle;
    }
    return Math.abs(data.rows[low][0] - step) <= Math.abs(data.rows[high][0] - step) ? low : high;
  }
  function show(index) {
    current = index;
    const row = data.rows[index];
    const x = data.left + (row[0] - data.x0) / (data.x1 - data.x0) * (data.right - data.left);
    crosshair.setAttribute("x1", x);
    crosshair.setAttribute("x2", x);
    crosshair.setAttribute("visibility", "visible");
    tip.replaceChildren();
    const head = document.createElement("div");
    head.className = "tip-step";
    head.textContent = "step " + row[0].toLocaleString();
    tip.append(head);
    data.labels.forEach((label, i) => {
      if (row[i + 1] === null) return;
      const line = document.createElement("div");
      const key = document.createElement("span");
      key.className = "tip-key s" + data.slots[i];
      const value = document.createElement("b");
      value.textContent = formatValue(row[i + 1]);
      const name = document.createElement("span");
      name.className = "tip-name";
      name.textContent = label;
      line.append(key, value, name);
      tip.append(line);
    });
    const box = svg.getBoundingClientRect(), frame = figure.getBoundingClientRect();
    const pointer = box.left - frame.left + x / data.width * box.width;
    tip.style.visibility = "visible";
    const left = pointer + 12 + tip.offsetWidth < frame.width ? pointer + 12 : pointer - 12 - tip.offsetWidth;
    tip.style.left = Math.max(0, left) + "px";
    tip.style.top = (box.top - frame.top + 8) + "px";
  }
  function hide() {
    crosshair.setAttribute("visibility", "hidden");
    tip.style.visibility = "hidden";
  }
  svg.addEventListener("pointermove", event => {
    const box = svg.getBoundingClientRect();
    const x = (event.clientX - box.left) / box.width * data.width;
    show(nearest(data.x0 + (x - data.left) / (data.right - data.left) * (data.x1 - data.x0)));
  });
  svg.addEventListener("pointerleave", hide);
  svg.addEventListener("focus", () => show(current < 0 ? data.rows.length - 1 : current));
  svg.addEventListener("blur", hide);
  svg.addEventListener("keydown", event => {
    if (event.key === "ArrowLeft") show(Math.max(0, current - 1));
    else if (event.key === "ArrowRight") show(Math.min(data.rows.length - 1, current + 1));
    else return;
    event.preventDefault();
  });
});
document.querySelectorAll("video").forEach(video => {
  video.addEventListener("mouseenter", () => video.play());
  video.addEventListener("mouseleave", () => video.pause());
});
"""

PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<style>
:root {{
  color-scheme: light;
  --page: #f9f9f9; --surface: #ffffff; --text: #191919; --text-secondary: #666666;
  --grid: #e7e7e7; --axis: #c2c2c2; --border: rgba(11, 11, 11, 0.10); --differs: #fff6dc;
  --series-1: #257de0; --series-2: #f47230; --series-3: #00b894; --series-4: #f2a600;
  --series-5: #ee7fac; --series-6: #008a17; --series-7: #6a4ce2; --series-8: #ec4647;
}}
@media (prefers-color-scheme: dark) {{
  :root {{
    color-scheme: dark;
    --page: #0b0b0b; --surface: #191919; --text: #efefef; --text-secondary: #9c9c9c;
    --grid: #303030; --axis: #474747; --border: rgba(255, 255, 255, 0.10); --differs: #3a3220;
    --series-1: #338ced; --series-2: #e76624; --series-3: #00a888; --series-4: #d28e05;
    --series-5: #e24d8b; --series-6: #0aac23; --series-7: #9887ef; --series-8: #eb6263;
  }}
}}
body {{ margin: 0; padding: 24px 32px 48px; background: var(--page); color: var(--text);
  font: 14px/1.45 system-ui, -apple-system, "Segoe UI", sans-serif; }}
h1 {{ font-size: 22px; margin: 0 0 4px; }}
h2 {{ font-size: 17px; margin: 32px 0 12px; }}
h3.group {{ grid-column: 1 / -1; font-size: 14px; margin: 12px 0 0; color: var(--text-secondary); }}
.status, .empty, .caption, .latest {{ color: var(--text-secondary); }}
.charts {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(420px, 1fr)); gap: 16px; }}
figure.chart {{ position: relative; margin: 0; padding: 12px 14px 8px; background: var(--surface);
  border: 1px solid var(--border); border-radius: 8px; }}
figcaption {{ display: flex; justify-content: space-between; gap: 12px; margin-bottom: 4px; }}
figcaption .title {{ font-weight: 600; }}
.legend {{ display: flex; flex-wrap: wrap; gap: 4px 14px; font-size: 12px; color: var(--text-secondary); }}
.legend b {{ color: var(--text); font-weight: 600; }}
.key svg {{ margin-right: 5px; }}
svg.plot {{ display: block; width: 100%; height: auto; outline: none; }}
svg.plot:focus-visible {{ outline: 2px solid var(--series-1); outline-offset: 2px; }}
.grid {{ stroke: var(--grid); stroke-width: 1; }}
.axis {{ stroke: var(--axis); stroke-width: 1; }}
.crosshair {{ stroke: var(--axis); stroke-width: 1; }}
.tick, .axis-title {{ fill: var(--text-secondary); font-size: 11px; font-variant-numeric: tabular-nums; }}
.series {{ fill: none; stroke-width: 2; stroke-linejoin: round; stroke-linecap: round; vector-effect: non-scaling-stroke; }}
.dot {{ stroke: var(--surface); stroke-width: 2; }}
.s0 {{ stroke: var(--series-1); }} .dot.s0, .tip-key.s0 {{ fill: var(--series-1); background: var(--series-1); }}
.s1 {{ stroke: var(--series-2); }} .dot.s1, .tip-key.s1 {{ fill: var(--series-2); background: var(--series-2); }}
.s2 {{ stroke: var(--series-3); }} .dot.s2, .tip-key.s2 {{ fill: var(--series-3); background: var(--series-3); }}
.s3 {{ stroke: var(--series-4); }} .dot.s3, .tip-key.s3 {{ fill: var(--series-4); background: var(--series-4); }}
.s4 {{ stroke: var(--series-5); }} .dot.s4, .tip-key.s4 {{ fill: var(--series-5); background: var(--series-5); }}
.s5 {{ stroke: var(--series-6); }} .dot.s5, .tip-key.s5 {{ fill: var(--series-6); background: var(--series-6); }}
.s6 {{ stroke: var(--series-7); }} .dot.s6, .tip-key.s6 {{ fill: var(--series-7); background: var(--series-7); }}
.s7 {{ stroke: var(--series-8); }} .dot.s7, .tip-key.s7 {{ fill: var(--series-8); background: var(--series-8); }}
.dot.s0, .dot.s1, .dot.s2, .dot.s3, .dot.s4, .dot.s5, .dot.s6, .dot.s7 {{ stroke: var(--surface); }}
.tip {{ position: absolute; visibility: hidden; pointer-events: none; z-index: 2; padding: 6px 9px;
  background: var(--surface); border: 1px solid var(--border); border-radius: 6px;
  box-shadow: 0 2px 8px rgba(0, 0, 0, 0.12); font-size: 12px; white-space: nowrap; }}
.tip-step {{ color: var(--text-secondary); margin-bottom: 2px; }}
.tip-key {{ display: inline-block; width: 12px; height: 2px; margin-right: 6px; vertical-align: middle; }}
.tip-name {{ color: var(--text-secondary); margin-left: 6px; }}
details {{ margin-top: 4px; font-size: 12px; color: var(--text-secondary); }}
details table {{ margin-top: 6px; border-collapse: collapse; font-variant-numeric: tabular-nums; }}
details td, details th {{ padding: 1px 10px 1px 0; text-align: right; color: var(--text); }}
table.kv {{ border-collapse: collapse; background: var(--surface); border: 1px solid var(--border);
  border-radius: 8px; font-variant-numeric: tabular-nums; }}
table.kv th, table.kv td {{ padding: 4px 14px; text-align: left; border-top: 1px solid var(--grid); }}
table.kv th {{ font-weight: 500; color: var(--text-secondary); }}
table.kv tr.differs td {{ background: var(--differs); }}
.scroll {{ overflow-x: auto; }}
table.media {{ border-collapse: collapse; }}
table.media th, table.media td {{ padding: 6px; vertical-align: top; text-align: left; border-top: 1px solid var(--grid); }}
table.media th.step {{ font-variant-numeric: tabular-nums; color: var(--text-secondary); font-weight: 500; }}
table.media video, table.media img {{ display: block; width: 320px; max-width: 40vw; border-radius: 4px; background: #000; }}
.caption {{ font-size: 12px; margin-top: 2px; max-width: 320px; }}
</style>
</head>
<body>
<h1>{title}</h1>
<div class="status">{status}</div>
<h2>Metrics</h2>
<div class="charts">{charts}</div>
<h2>Summary</h2>
{summary}
<h2>Config</h2>
{config}
{media}
<script>{script}</script>
</body>
</html>
"""


def main():
    parser = argparse.ArgumentParser(description="Write a static dashboard for one or more runs.")
    parser.add_argument("runs", nargs="+", type=Path, help="run folders, such as runs/flow-v1")
    parser.add_argument(
        "--out", type=Path, default=None, help="default: <run>/index.html, or the runs' parent"
    )
    arguments = parser.parse_args()
    print(write_dashboard(arguments.runs, arguments.out))


if __name__ == "__main__":
    main()
