"""Each run is a folder holding config.json, metrics.jsonl, media.jsonl, media/, checkpoints/ and summary.json.

Every log call adds one JSON line to a file, so the dashboard, the Swift viewer or a plain `tail -f` can read a run while it is still going. summary.json holds the latest value of every key. It is rewritten in one step on each call, so a reader never sees half a file.
"""

import json
import math
import os
import re
import shutil
import time
from datetime import datetime
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from PIL import Image

RESERVED_SUMMARY_KEYS = ["status", "project", "created", "last_step", "wall_time"]


def init(project="rockbot", name=None, config=None, root="runs", resume=False, wandb=False):
    """Start a run in root/name. If that folder already exists this raises an error, unless resume=True, which adds to the existing run."""
    if name is None:
        name = datetime.now().strftime("%Y%m%d-%H%M%S")
    return Run(Path(root) / name, project, config or {}, resume=resume, mirror_wandb=wandb)


class Run:
    def __init__(self, path, project, config, resume=False, mirror_wandb=False):
        self.path = Path(path)
        self.name = self.path.name
        self.project = project
        self.summary = {}
        self.last_step = -1
        self.created = datetime.now().isoformat(timespec="seconds")
        previous_wall_time = 0.0

        if self.path.exists() and any(self.path.iterdir()):
            if not resume:
                raise FileExistsError(f"{self.path} exists; pick another name or pass resume=True")
            previous = read_json(self.path / "summary.json")
            self.created = previous.get("created", self.created)
            self.last_step = previous.get("last_step", -1)
            previous_wall_time = previous.get("wall_time", 0.0)
            self.summary = {
                key: value for key, value in previous.items() if key not in RESERVED_SUMMARY_KEYS
            }
            config = {**read_json(self.path / "config.json"), **config}

        (self.path / "media").mkdir(parents=True, exist_ok=True)
        (self.path / "checkpoints").mkdir(exist_ok=True)
        self.config = {key: json_config_value(value) for key, value in config.items()}
        write_json(self.path / "config.json", self.config)
        self.start_time = time.time() - previous_wall_time
        self.status = "running"
        self.write_summary()

        self.wandb = None
        if mirror_wandb:
            try:
                import wandb
            except ImportError as error:
                raise ImportError(
                    "mirroring to wandb needs the wandb package: uv add wandb"
                ) from error
            self.wandb = wandb
            wandb.init(
                project=project,
                name=self.name,
                config=self.config,
                resume="allow" if resume else None,
            )

    def wall_time(self):
        return round(time.time() - self.start_time, 3)

    def next_step(self, step):
        step = self.last_step + 1 if step is None else int(step)
        self.last_step = max(self.last_step, step)
        return step

    def log(self, metrics, step=None):
        values = {}
        for key, value in metrics.items():
            if key in ("step", "wall_time"):
                raise ValueError(
                    f"{key!r} is a field of every metrics.jsonl row; log it as, say, episode/{key}"
                )
            values[key] = json_metric_value(key, value)
        step = self.next_step(step)
        append_line(
            self.path / "metrics.jsonl", {"step": step, "wall_time": self.wall_time(), **values}
        )
        self.summary.update(values)
        self.write_summary()
        if self.wandb is not None:
            self.wandb.log(dict(metrics), step=step)

    def log_video(self, key, video, step=None, fps=20, caption=""):
        """Log a video. Pass either a list or array of (H, W, 3) frames, which is encoded here as H.264, or the path of an existing mp4."""
        step = self.next_step(step)
        if isinstance(video, (str, Path)):
            path = self.media_path(key, step, Path(video).suffix or ".mp4")
            shutil.copyfile(video, path)
        else:
            path = self.media_path(key, step, ".mp4")
            write_video(path, video, fps)
        self.add_media(step, key, "video", path, caption)
        if self.wandb is not None:
            self.wandb.log({key: self.wandb.Video(str(path), fps=fps, caption=caption)}, step=step)
        return path

    def log_image(self, key, image, step=None, caption=""):
        """Log an image. Pass an (H, W, 3) or (H, W) array of uint8 values or floats in [0, 1], or the path of an existing image."""
        step = self.next_step(step)
        if isinstance(image, (str, Path)):
            path = self.media_path(key, step, Path(image).suffix or ".png")
            shutil.copyfile(image, path)
        else:
            path = self.media_path(key, step, ".png")
            Image.fromarray(to_rgb_uint8(image)).save(path)
        self.add_media(step, key, "image", path, caption)
        if self.wandb is not None:
            self.wandb.log({key: self.wandb.Image(str(path), caption=caption)}, step=step)
        return path

    def save_checkpoint(self, checkpoint, step):
        import torch

        path = self.path / "checkpoints" / f"step_{int(step):06d}.pt"
        torch.save(checkpoint, path)
        return path

    def finish(self, dashboard=True):
        self.status = "finished"
        self.write_summary()
        if dashboard:
            from rockbot_core.runlog.dashboard import write_dashboard

            write_dashboard([self.path])
        if self.wandb is not None:
            self.wandb.summary.update(self.summary)
            self.wandb.finish()

    def media_path(self, key, step, suffix):
        folder = self.path / "media" / safe_key(key)
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"step_{step:06d}{suffix}"
        count = 1
        while path.exists():
            path = folder / f"step_{step:06d}_{count}{suffix}"
            count += 1
        return path

    def add_media(self, step, key, media_type, path, caption):
        row = {
            "step": step,
            "key": key,
            "type": media_type,
            "path": path.relative_to(self.path).as_posix(),
            "caption": caption,
        }
        append_line(self.path / "media.jsonl", row)

    def write_summary(self):
        summary = {
            "status": self.status,
            "project": self.project,
            "created": self.created,
            "last_step": self.last_step,
            "wall_time": self.wall_time(),
        }
        summary.update({key: json_config_value(value) for key, value in self.summary.items()})
        write_json(self.path / "summary.json", summary)


def json_metric_value(key, value):
    if hasattr(value, "item"):
        if math.prod(getattr(value, "shape", ())) != 1:
            raise TypeError(
                f"{key}: cannot log an array; log numbers, or use log_image and log_video"
            )
        value = value.item()
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int) or value is None or isinstance(value, str):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    raise TypeError(
        f"{key}: cannot log a {type(value).__name__}; log numbers, or use log_image and log_video"
    )


def json_config_value(value):
    """Make a value JSON-safe: paths become strings, tuples become lists, numpy values become plain numbers and NaN becomes null."""
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): json_config_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_config_value(item) for item in value]
    if isinstance(value, np.ndarray):
        return json_config_value(value.tolist())
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def safe_key(key):
    cleaned = re.sub(r"[^A-Za-z0-9_./-]", "_", key).replace("..", "_")
    return cleaned.strip("/") or "media"


def to_rgb_uint8(image):
    image = np.asarray(image)
    if np.issubdtype(image.dtype, np.floating):
        image = (np.clip(image, 0.0, 1.0) * 255).round()
    image = np.clip(image, 0, 255).astype(np.uint8)
    if image.ndim == 2:
        image = np.stack([image, image, image], axis=-1)
    return np.ascontiguousarray(image[..., :3])


class VideoWriter:
    """Write an H.264 video one frame at a time, so a long video never has to fit in memory.

    It uses the yuv420p pixel format, which every browser can play. Odd frame sizes are padded to even ones. bitrate, in bits per second, limits the file size. Without it, the encoder picks the size from a quality setting.
    """

    def __init__(self, path, fps=20, bitrate=None):
        self.path = str(path)
        self.fps = fps
        self.bitrate = bitrate
        self.writer = None

    def append(self, frame):
        frame = to_rgb_uint8(frame)
        if self.writer is None:
            height, width = frame.shape[:2]
            self.padding = (height % 2, width % 2)
            self.writer = imageio_ffmpeg.write_frames(
                self.path,
                (width + self.padding[1], height + self.padding[0]),
                fps=self.fps,
                codec="libx264",
                pix_fmt_out="yuv420p",
                macro_block_size=2,
                bitrate=self.bitrate,
                output_params=["-movflags", "+faststart"],
            )
            self.writer.send(None)
        if any(self.padding):
            frame = np.pad(frame, ((0, self.padding[0]), (0, self.padding[1]), (0, 0)), mode="edge")
        self.writer.send(np.ascontiguousarray(frame))

    def close(self):
        if self.writer is None:
            raise ValueError("no frames to encode")
        self.writer.close()


def write_video(path, frames, fps):
    writer = VideoWriter(path, fps)
    for frame in frames:
        writer.append(frame)
    writer.close()


def append_line(path, row):
    with open(path, "a") as file:
        file.write(json.dumps(row) + "\n")


def write_json(path, data):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n")
    os.replace(temporary, path)


def read_json(path):
    path = Path(path)
    return json.loads(path.read_text()) if path.exists() else {}


def read_jsonl(path):
    """Read every complete JSON line. A last line that is still being written is skipped."""
    path = Path(path)
    if not path.exists():
        return []
    rows = []
    for line in path.read_text().splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows
