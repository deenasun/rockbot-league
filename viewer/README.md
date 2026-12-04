# Rockbot

The Mac viewer for the sim: live cameras and driving, recorded episodes, and training runs. SwiftUI on the Swift
Package Manager with the Command Line Tools (no Xcode).

```bash
cd viewer
sh scripts/test.sh                                   # tests
sh scripts/bundle.sh --install                       # build build/Rockbot.app and copy it to ~/Applications
build/Rockbot.app/Contents/MacOS/Rockbot --snapshot build/snapshots   # every screen to PNG from sample data, no window
open -n -g ~/Applications/Rockbot.app                # run it without bringing it to the front
```

The sim server it connects to: `cd .. && uv run python -m rockbot_core.sim.server --port 8765`.

## Sections

- **Live** talks to the server at `http://127.0.0.1:8765` (editable in the top bar). Tiles for every camera `/info`
  lists, fetched only while on screen: the main camera at 20 fps, the others at 5 (4 as thumbnails). Click a tile to
  make it the main camera, double-click it for the large view. A map from `/state` at 20 Hz with the plan and the
  policy's samples; scene, seed, reset, pause, step, speed, mode, checkpoint and record.
- **Replay** lists `data/raw/<collection>/<scene>/episode_*/` and plays every camera's mp4 on one timeline, with the
  trajectory from `trajectory.json` on the map. Space plays and pauses.
- **Runs** lists `runs/*/`: every key in `metrics.jsonl` charted by prefix, several runs overlaid; `media.jsonl` as a
  grid with a row per step and a column per key; `summary.json` and `config.json` side by side.

## Driving (Live, Drive mode)

| Input | Effect |
|---|---|
| `w` / `x` | linear speed up / down by 0.01 m/s |
| `a` / `d` | turn rate left / right by 0.1 rad/s |
| `s` or space | stop |
| arrow keys, held | 0.22 m/s forward or back, 1.42 rad/s turning, while held |
| gamepad left stick | speed and turn, up to 0.22 m/s and 2.84 rad/s |

Commands go to `/cmd` at 20 Hz while in Drive.

## Settings

- `ROCKBOT_ROOT=<folder>` is where `data/raw` and `runs` are read from (default `~/Documents/rockbot-league`).
- `ROCKBOT_SERVER=<url>` overrides the saved server address for one launch.
- `ROCKBOT_SECTION=replay` or `runs` opens that section first.
- The app writes nothing but the server address (user defaults, `local.rockbot.mac`).
- The first read of `~/Documents` asks for folder access once. The build is ad-hoc signed; on another Mac the first
  launch needs System Settings > Privacy & Security > Open Anyway.

## Layout

- `Sources/RockbotKit`: the data layer with no UI (protocol and client, teleop, episodes and trajectories, runs and
  metrics, sample data). The tests cover it.
- `Sources/Rockbot`: the app. Screens take plain values, so `Snapshot.swift` renders each one from sample data.
