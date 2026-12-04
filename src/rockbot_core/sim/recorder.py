"""Writes one raw episode folder: meta.json, states.npz, trajectory.json and one H.264 mp4 per camera at 20 fps, where
video frame i is states row i and row 0 is the state before the first command. Every episode's clock starts at 0.0,
also when the live server starts recording partway through a run.

    recorder = Recorder(world, collection="v1", planner="scripted")
    result = run_episode(world, planner, on_step=recorder.on_step)
    recorder.finish(result)
"""

import json
from datetime import datetime
from pathlib import Path

import imageio.v2 as imageio
import numpy as np

from rockbot_core.field import CHUNK_SIZE, CONTROL_DT, PHYSICS_DT, goal_scored

# the folder holding pyproject.toml, so data lands in the repo whatever the working directory
REPOSITORY = next(
    (folder for folder in Path(__file__).resolve().parents if (folder / "pyproject.toml").exists()),
    Path.cwd(),
)
RAW_ROOT = REPOSITORY / "data" / "raw"
FPS = round(1 / CONTROL_DT)
TRAJECTORY_STRIDE = 2  # 20 Hz rows to the viewer's 10 Hz
STATE_KEYS = (
    "time",
    "robot",
    "robot_velocity",
    "ball",
    "ball_velocity",
    "defender",
    "command",
    "plan",
    "odom",
    "imu",
    "wheel_positions",
    "scan",
)


def rounded(rows, digits=4):
    return np.round(np.asarray(rows, dtype=np.float64), digits).tolist()


class Recorder:
    def __init__(
        self,
        world,
        collection,
        planner="scripted",
        root=RAW_ROOT,
        folder=None,
        cameras=None,
        size=None,
        video=True,
        overlay=False,
    ):
        self.world = world
        self.collection = collection
        self.planner = planner
        self.cameras = list(world.cameras if cameras is None else cameras) if video else []
        self.size = tuple(size or world.render_size)
        self.overlay = overlay
        if folder is None:
            folder = Path(root) / collection / world.scene_name / f"episode_{world.seed:04d}"
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.writers = {
            camera: imageio.get_writer(
                self.folder / f"{camera}.mp4",
                fps=FPS,
                codec="libx264",
                quality=None,
                pixelformat="yuv420p",
                output_params=["-crf", "23", "-preset", "veryfast"],
                ffmpeg_log_level="error",
            )
            for camera in self.cameras
        }
        self.rows = []
        self.add_row(world.state())

    def add_row(self, state):
        sensors = self.world.sensors()
        self.rows.append(
            {
                "time": state.time,
                "robot": state.robot,
                "robot_velocity": state.robot_velocity,
                "ball": state.ball,
                "ball_velocity": state.ball_velocity,
                "defender": np.full(3, np.nan) if state.defender is None else state.defender,
                "command": np.zeros(2),
                "plan": self.rows[-1]["plan"] if self.rows else np.full((CHUNK_SIZE, 3), np.nan),
                "odom": sensors["odom"],
                "imu": sensors["imu"],
                "wheel_positions": sensors["wheel_positions"],
                "scan": sensors["scan"],
            }
        )
        for camera, writer in self.writers.items():
            writer.append_data(self.world.render(camera, *self.size, overlay=self.overlay))

    def on_step(self, world, state, command, waypoints):
        """run_episode's callback: the command and plan belong to the previous row, the new state starts a row."""
        self.rows[-1]["command"] = np.asarray(command, dtype=np.float64)
        if waypoints is not None:
            self.rows[-1]["plan"] = np.asarray(waypoints, dtype=np.float64)
        if self.overlay:
            world.set_overlay(None if waypoints is None else [waypoints])
        self.add_row(state)

    def finish(self, result=None):
        """Closes the videos and writes states.npz, trajectory.json and meta.json. Returns the episode folder."""
        for writer in self.writers.values():
            writer.close()
        self.writers = {}
        arrays = {
            key: np.array([row[key] for row in self.rows], dtype=np.float64) for key in STATE_KEYS
        }
        # the episode's own clock: zero at row 0 even when recording started partway through a run
        arrays["time"] = arrays["time"] - arrays["time"][0]
        arrays["scan"] = arrays["scan"].astype(np.float16)
        np.savez_compressed(self.folder / "states.npz", **arrays)

        has_defender = not np.isnan(arrays["defender"][0, 0])
        rows = slice(0, None, TRAJECTORY_STRIDE)
        trajectory = {
            "time": rounded(arrays["time"][rows], 3),
            "robot": rounded(arrays["robot"][rows]),
            "ball": rounded(arrays["ball"][rows]),
            "defender": rounded(arrays["defender"][rows]) if has_defender else None,
            "command": rounded(arrays["command"][rows]),
        }
        (self.folder / "trajectory.json").write_text(json.dumps(trajectory))

        result = result or {}
        scored = [goal_scored(ball) for ball in arrays["ball"]]
        scored_index = scored.index(True) if any(scored) else None
        score_time = result.get("score_time")
        if score_time is None and "success" not in result and scored_index is not None:
            score_time = float(arrays["time"][scored_index])
        meta = {
            "scene": self.world.scene_name,
            "seed": self.world.seed,
            "collection": self.collection,
            "planner": self.planner,
            "success": bool(result.get("success", scored_index is not None)),
            "score_time": score_time,
            "scored_index": scored_index,
            "duration": float(result.get("duration", arrays["time"][-1])),
            "control_dt": CONTROL_DT,
            "physics_dt": PHYSICS_DT,
            "fps": FPS,
            "cameras": list(self.cameras),
            "video_size": list(self.size),
            "initial": {
                "robot": rounded(arrays["robot"][0]),
                "ball": rounded(arrays["ball"][0]),
                "defender": rounded(arrays["defender"][0]) if has_defender else None,
            },
            "side": result.get("side"),
            "created": datetime.now().isoformat(timespec="seconds"),
        }
        (self.folder / "meta.json").write_text(json.dumps(meta, indent=2))
        return self.folder
