"""Make one video per showcase start that shows every checkpoint's attempt side by side, playing in sync, so you can watch the policy improve over training.

uv run python -m rockbot_core.learning.progression runs/flow-v1 [runs/mse-v1 ...]

Writes runs/<run>/progression/<scene>.mp4 for every showcase video the run logged. Each tile shows the first camera view from one evaluation of the same start, labeled with its training step and outcome. A tile whose episode ends early freezes on its last frame and dims. The bitrate depends on the video's length, so each file stays under about 8 MB.
"""

import argparse
import math
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont

from rockbot_core.runlog.run import VideoWriter, read_json, read_jsonl

SIZE_BUDGET = 7.0e6
MAX_BITRATE = 4.0e6
LABEL_HEIGHT = 22


def rollout_videos(run):
    """Group the run's rollout/ videos by key, as {key: [(step, path, caption), ...]} in step order."""
    videos = {}
    for item in read_jsonl(Path(run) / "media.jsonl"):
        if item["type"] == "video" and item["key"].startswith("rollout/"):
            videos.setdefault(item["key"], []).append(
                (item["step"], Path(run) / item["path"], item["caption"])
            )
    return {key: sorted(entries) for key, entries in videos.items()}


def tile_label(step, caption):
    outcome = caption if caption.startswith("scored") else "missed"
    return f"step {step:,}, {outcome}"


def video_frames(path):
    reader = imageio_ffmpeg.read_frames(str(path))
    width, height = next(reader)["size"]
    for frame in reader:
        yield np.frombuffer(frame, np.uint8).reshape(height, width, 3)


def write_progression(entries, out, tile_width, fps=20):
    """Arrange the videos in entries, each (step, path, caption), in a grid, filled row by row in step order."""
    columns = math.ceil(math.sqrt(len(entries)))
    rows = math.ceil(len(entries) / columns)
    lengths = [imageio_ffmpeg.count_frames_and_secs(str(path))[0] for _, path, _ in entries]
    total = max(lengths)
    bitrate = int(min(MAX_BITRATE, SIZE_BUDGET * 8 / (total / fps)))
    readers = [video_frames(path) for _, path, _ in entries]
    labels = [tile_label(step, caption) for step, _, caption in entries]
    font = ImageFont.truetype(font_manager.findfont("DejaVu Sans"), 14)
    shown = [None] * len(entries)
    finished = [False] * len(entries)

    writer = VideoWriter(out, fps, bitrate=bitrate)
    for _ in range(total):
        for tile, reader in enumerate(readers):
            frame = None if finished[tile] else next(reader, None)
            if frame is not None:
                shown[tile] = frame[:, :tile_width].copy()
                shown[tile][:LABEL_HEIGHT] = (shown[tile][:LABEL_HEIGHT] * 0.3).astype(np.uint8)
            elif not finished[tile]:
                finished[tile] = True
                shown[tile] = (shown[tile] * 0.6).astype(np.uint8)
        height = shown[0].shape[0]
        canvas = Image.new("RGB", (columns * tile_width, rows * height), (24, 24, 24))
        draw = ImageDraw.Draw(canvas)
        for tile, frame in enumerate(shown):
            x, y = (tile % columns) * tile_width, (tile // columns) * height
            canvas.paste(Image.fromarray(frame), (x, y))
            draw.text((x + 6, y + 3), labels[tile], fill=(255, 255, 255), font=font)
        writer.append(np.asarray(canvas))
    writer.close()
    return total, bitrate


def write_run_progressions(run):
    run = Path(run)
    tile_width = read_json(run / "config.json")["video_size"][0]
    videos = rollout_videos(run)
    scenes = [key.split("/", 1)[1].rsplit("_", 1)[0] for key in videos]
    outputs = []
    for (key, entries), scene in zip(videos.items(), scenes):
        name = scene if scenes.count(scene) == 1 else key.split("/", 1)[1]
        out = run / "progression" / f"{name}.mp4"
        out.parent.mkdir(exist_ok=True)
        frames, bitrate = write_progression(entries, out, tile_width)
        outputs.append(out)
        print(
            f"{out}: {len(entries)} tiles, {frames} frames, {bitrate / 1e6:.2f} Mbit/s, "
            f"{out.stat().st_size / 1e6:.1f} MB"
        )
    return outputs


def main():
    parser = argparse.ArgumentParser(
        description="Write runs/<run>/progression/<scene>.mp4 for every run given."
    )
    parser.add_argument("runs", nargs="+", type=Path)
    for run in parser.parse_args().runs:
        write_run_progressions(run)


if __name__ == "__main__":
    main()
