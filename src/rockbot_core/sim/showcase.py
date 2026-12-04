"""Make showcase videos and contact sheets in data/showcase/.

For each scene, the scripted expert plays one episode. Four camera views are tiled 2x2 with labels into a 960x720 mp4 that lasts 8 to 12 seconds, speeding the episode up or slowing it down to fit. Each scene also gets one PNG showing every camera at the start, the middle and the goal.

    uv run python -m rockbot_core.sim.showcase --seed 0
"""

import argparse
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from rockbot_core.field import CONTROL_DT, EPISODE_TIME
from rockbot_core.planners.scripted import ScriptedPlanner
from rockbot_core.runner import Pilot, run_episode
from rockbot_core.sim.scenes import list_scenes
from rockbot_core.sim.world import CAMERAS, World

OUTPUT = Path("data/showcase")
TILE_VIEWS = ("overhead", "broadcast", "chase", "onboard")
TILE_SIZE = (480, 360)
SHEET_SIZE = (320, 240)
FPS = round(1 / CONTROL_DT)
CLIP_SECONDS = (8.0, 12.0)
SEED_TRIES = 6


def font(size):
    return ImageFont.load_default(size=size)


def label(image, text, corner="left", size=18):
    draw = ImageDraw.Draw(image)
    left, top, right, bottom = draw.textbbox((0, 0), text, font=font(size))
    x = 8 if corner == "left" else image.width - (right - left) - 16
    draw.rectangle([x - 4, 6, x + right - left + 4, 10 + bottom], fill=(0, 0, 0))
    draw.text((x, 8 - top + 1), text, fill=(255, 255, 255), font=font(size))
    return image


def pick_episode(world, scene, seed):
    """Starting at seed, find the first seed where the expert scores. Return it with the number of control steps it took."""
    for candidate in range(seed, seed + SEED_TRIES):
        world.reset(scene, candidate)
        result = run_episode(world, ScriptedPlanner())
        if result["success"]:
            return candidate, result["steps"]
    return seed, round(EPISODE_TIME / CONTROL_DT)


def tiled_frame(world, scene, seed, speed):
    tiles = []
    for camera in TILE_VIEWS:
        tile = label(Image.fromarray(world.render(camera, *TILE_SIZE)), camera)
        tiles.append(tile)
    caption = f"{scene}  seed {seed}  t {world.time:4.1f} s" + (
        f"  {speed:.1f}x" if abs(speed - 1) > 0.05 else ""
    )
    label(tiles[0], caption, corner="right", size=16)
    frame = Image.new("RGB", (2 * TILE_SIZE[0], 2 * TILE_SIZE[1]))
    for index, tile in enumerate(tiles):
        frame.paste(tile, ((index % 2) * TILE_SIZE[0], (index // 2) * TILE_SIZE[1]))
    return np.asarray(frame)


def sheet_row(world, moment):
    row = []
    for camera in CAMERAS:
        tile = label(Image.fromarray(world.render(camera, *SHEET_SIZE)), camera, size=14)
        row.append(tile)
    label(row[0], moment, corner="right", size=14)
    return row


def showcase_scene(world, scene, seed, output):
    seed, steps = pick_episode(world, scene, seed)
    frame_count = int(np.clip(steps + 1, CLIP_SECONDS[0] * FPS, CLIP_SECONDS[1] * FPS))
    frame_steps = np.round(np.linspace(0, steps, frame_count)).astype(int)
    speed = steps / (frame_count - 1)
    world.reset(scene, seed)
    pilot = Pilot(ScriptedPlanner())
    pilot.reset(seed)
    moments = {0: "start", steps // 2: "middle"}
    rows = []
    clip_path = output / f"{scene}.mp4"
    writer = imageio.get_writer(
        clip_path,
        fps=FPS,
        codec="libx264",
        quality=None,
        pixelformat="yuv420p",
        output_params=["-crf", "23", "-preset", "veryfast"],
        ffmpeg_log_level="error",
    )
    score_step = None
    for step in range(steps + 1):
        if step in moments:
            rows.append(sheet_row(world, moments[step]))
        repeats = np.count_nonzero(frame_steps == step)
        if repeats:
            frame = tiled_frame(world, scene, seed, speed)
            for _ in range(repeats):
                writer.append_data(frame)
        if step == steps:
            break
        command, waypoints = pilot.act(world.state(), world.scan())
        world.set_overlay([waypoints])
        world.step(float(command[0]), float(command[1]))
        if score_step is None and world.scored():
            score_step = step + 1
            rows.append(sheet_row(world, f"goal at {world.time:.1f} s"))
    writer.close()
    if score_step is None:
        rows.append(sheet_row(world, "end, no goal"))
    world.set_overlay(None)
    sheet = Image.new("RGB", (len(CAMERAS) * SHEET_SIZE[0], len(rows) * SHEET_SIZE[1]))
    for row_index, row in enumerate(rows):
        for column, tile in enumerate(row):
            sheet.paste(tile, (column * SHEET_SIZE[0], row_index * SHEET_SIZE[1]))
    sheet_path = output / f"{scene}.png"
    sheet.save(sheet_path)
    return {
        "scene": scene,
        "seed": seed,
        "scored": score_step is not None,
        "speed": round(speed, 2),
        "clip_seconds": round(frame_count / FPS, 1),
        "clip": str(clip_path),
        "sheet": str(sheet_path),
    }


def main():
    parser = argparse.ArgumentParser(description="Render the showcase clips and contact sheets.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--scenes", default="all")
    parser.add_argument("--output", default=str(OUTPUT))
    arguments = parser.parse_args()
    output = Path(arguments.output)
    output.mkdir(parents=True, exist_ok=True)
    world = World(cameras=CAMERAS)
    scenes = list_scenes() if arguments.scenes == "all" else arguments.scenes.split(",")
    for scene in scenes:
        summary = showcase_scene(world, scene, arguments.seed, output)
        print(
            f"{scene}: seed {summary['seed']}, {'goal' if summary['scored'] else 'no goal'}, "
            f"{summary['clip_seconds']} s clip at {summary['speed']}x -> {summary['clip']}, {summary['sheet']}"
        )
    world.close()


if __name__ == "__main__":
    main()
