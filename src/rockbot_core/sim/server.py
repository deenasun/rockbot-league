"""The live simulator behind the viewer app. It runs the world in real time on a background thread and serves JSON and JPEG frames over plain HTTP on 127.0.0.1.

    uv run python -m rockbot_core.sim.server --port 8765 --scene kickoff --seed 0

There are three modes:

- drive: you send commands with POST /cmd. The robot stops if no command arrives for 0.5 s.
- autopilot: the scripted expert drives.
- policy: a FlowPlanner checkpoint drives, and /state reports the plans it sampled.

The viewer app is the client; see viewer/README.md. Recordings go to data/raw/teleop and checkpoints are listed from runs/. Both paths are in the repo, whichever directory the server starts from.

Only one thread touches the world. On macOS, an OpenGL context stays tied to the first thread that renders with it, so the HTTP threads never use the world directly. Instead they hand a job to the sim thread and wait for the answer.
"""

import argparse
import io
import json
import queue
import signal
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
from PIL import Image

from rockbot_core.field import (
    CONTROL_DT,
    FIELD_LENGTH,
    FIELD_WIDTH,
    GOAL_WIDTH,
    MAX_ANGULAR,
    MAX_LINEAR,
    POST_GOAL_TIME,
)
from rockbot_core.sim.recorder import RAW_ROOT, REPOSITORY, Recorder
from rockbot_core.sim.scenes import list_scenes
from rockbot_core.sim.world import CAMERAS, World

RUNS_ROOT = REPOSITORY / "runs"
MODES = ("drive", "autopilot", "policy")
DEADMAN = 0.5
FRAME_CACHE_TIME = 0.05
MAX_RENDERERS = 6
SAMPLE_COUNT = 8
JPEG_QUALITY = 85
RECORD_CAMERAS = ("overhead", "onboard", "chase", "broadcast")
RECORD_SIZE = (320, 240)


def as_list(array):
    return None if array is None else np.round(np.asarray(array, dtype=np.float64), 5).tolist()


def make_pilot(mode, checkpoint=None):
    """Return the Pilot for a mode: None for drive, the scripted expert for autopilot, or a flow checkpoint for policy.

    If a relative checkpoint path is not found in the working directory, it is looked up in the repo.
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {', '.join(MODES)}")
    if mode == "drive":
        return None
    from rockbot_core.runner import Pilot

    if mode == "autopilot":
        from rockbot_core.planners.scripted import ScriptedPlanner

        return Pilot(ScriptedPlanner())
    if not checkpoint:
        raise ValueError("policy mode needs a checkpoint path")
    path = Path(checkpoint)
    if not path.exists() and (REPOSITORY / path).exists():
        path = REPOSITORY / path
    from rockbot_core.planners.flow import FlowSampler

    try:
        return Pilot(FlowSampler(path))
    except Exception as error:
        raise ValueError(f"could not load {checkpoint}: {error}") from error


class Simulation:
    """Holds the world, its mode and its recorder. Only the sim thread uses them: it steps the world in real time and runs requests."""

    def __init__(
        self, scene="kickoff", seed=0, size=(640, 480), raw_root=RAW_ROOT, runs_root=RUNS_ROOT
    ):
        self.world = World(scene, seed, cameras=CAMERAS, render_size=size)
        self.raw_root = Path(raw_root)
        self.runs_root = Path(runs_root)
        self.jobs = queue.Queue()
        self.wake = threading.Event()
        self.mode = "drive"
        self.checkpoint = None
        self.pilot = None
        self.plans_seen = 0
        self.paused = False
        self.speed = 1.0
        self.drive_command = np.zeros(2)
        self.last_command_time = -np.inf
        self.recorder = None
        self.frames = {}
        self.sizes = []
        self.running = False
        self.thread = None
        self.clear_episode()

    def clear_episode(self):
        self.command = np.zeros(2)
        self.plan = None
        self.samples = None
        self.score_time = None
        self.world.set_overlay(None)

    # The sim thread.

    def start(self):
        self.running = True
        self.thread = threading.Thread(target=self.loop, daemon=True)
        self.thread.start()

    def stop(self):
        if self.running:
            self.call(self.stop_recording)
            self.running = False
            self.wake.set()
            self.thread.join(timeout=2)

    def call(self, function, *arguments):
        """Run function on the sim thread and return its result. If it raises, raise the same error here."""
        job = {"function": function, "arguments": arguments, "done": threading.Event()}
        self.jobs.put(job)
        self.wake.set()
        job["done"].wait()
        if "error" in job:
            raise job["error"]
        return job["result"]

    def loop(self):
        next_tick = time.monotonic()
        while self.running:
            self.wake.clear()
            while not self.jobs.empty():
                job = self.jobs.get()
                try:
                    job["result"] = job["function"](*job["arguments"])
                except Exception as error:  # noqa: BLE001 -- pass any error back to the thread that asked.
                    job["error"] = error
                job["done"].set()
            if time.monotonic() >= next_tick:
                if not self.paused:
                    self.tick()
                next_tick += CONTROL_DT / self.speed
                next_tick = max(next_tick, time.monotonic())
            self.wake.wait(max(0.0, next_tick - time.monotonic()))
        self.world.close()

    def tick(self):
        state = self.world.state()
        waypoints = None
        if self.mode == "drive":
            fresh = time.monotonic() - self.last_command_time < DEADMAN
            command = self.drive_command if fresh else np.zeros(2)
        else:
            command, waypoints = self.pilot.act(state, self.world.scan())
            if self.mode == "policy" and self.pilot.plans != self.plans_seen:
                self.plans_seen = self.pilot.plans
                self.samples = np.asarray(self.pilot.planner.plan_samples(state, SAMPLE_COUNT))
        state = self.world.step(float(command[0]), float(command[1]))
        self.command = np.asarray(command, dtype=np.float64)
        self.plan = waypoints
        overlay = [] if waypoints is None else [waypoints]
        if self.samples is not None:
            overlay += list(self.samples)
        self.world.set_overlay(overlay)
        if self.recorder is not None:
            self.recorder.on_step(self.world, state, command, waypoints)
        if self.score_time is None and self.world.scored():
            self.score_time = state.time
        if (
            self.recorder is not None
            and self.score_time is not None
            and state.time - self.score_time >= POST_GOAL_TIME - 1e-6
        ):
            self.stop_recording()

    # Recording.

    def start_recording(self):
        folder = self.raw_root / "teleop" / self.world.scene_name
        numbers = [
            int(path.name[8:]) for path in folder.glob("episode_*") if path.name[8:].isdigit()
        ]
        folder = folder / f"episode_{max(numbers, default=-1) + 1:04d}"
        planner = "teleop" if self.mode == "drive" else self.pilot.planner.name
        self.recorder = Recorder(
            self.world,
            "teleop",
            planner=planner,
            folder=folder,
            cameras=RECORD_CAMERAS,
            size=RECORD_SIZE,
        )

    def stop_recording(self):
        if self.recorder is None:
            return None
        side = None if self.pilot is None else getattr(self.pilot.planner, "side", None)
        folder = self.recorder.finish({"side": side})
        self.recorder = None
        return str(folder)

    # Requests. Everything below except info and frame runs on the sim thread through call.

    def info(self):
        checkpoints = sorted(str(path) for path in self.runs_root.glob("*/checkpoints/*.pt"))
        return {
            "scenes": list_scenes(),
            "cameras": list(CAMERAS),
            "modes": list(MODES),
            "checkpoints": checkpoints,
            "control_dt": CONTROL_DT,
        }

    def frame(self, camera, width=None, height=None):
        """Return a JPEG frame. Use the cached one if it is recent. Otherwise render on the sim thread and encode on this one."""
        if camera not in CAMERAS:
            raise ValueError(f"unknown camera {camera!r}; cameras: {', '.join(CAMERAS)}")
        width = width or self.world.render_size[0]
        height = height or self.world.render_size[1]
        if not (16 <= width <= 1280 and 16 <= height <= 960):
            raise ValueError("width must be 16 to 1280 and height 16 to 960")
        key = (camera, width, height)
        cached = self.frames.get(key)
        if cached is not None and time.monotonic() - cached[0] < FRAME_CACHE_TIME:
            return cached[1]
        pixels = self.call(self.render, camera, width, height)
        buffer = io.BytesIO()
        Image.fromarray(pixels).save(buffer, "JPEG", quality=JPEG_QUALITY)
        self.frames[key] = (time.monotonic(), buffer.getvalue())
        return self.frames[key][1]

    def render(self, camera, width, height):
        # Keep renderers for at most MAX_RENDERERS frame sizes, so resizing a window does not pile up OpenGL contexts.
        if (width, height) in self.sizes:
            self.sizes.remove((width, height))
        self.sizes.append((width, height))
        while len(self.sizes) > MAX_RENDERERS:
            renderer = self.world.renderers.pop(self.sizes.pop(0), None)
            if renderer is not None:
                renderer.close()
        return self.world.render(camera, width, height)

    def state(self, body=None):
        state = self.world.state()
        return {
            "time": round(state.time, 4),
            "scene": self.world.scene_name,
            "seed": self.world.seed,
            "mode": self.mode,
            "checkpoint": self.checkpoint,
            "paused": self.paused,
            "recording": self.recorder is not None,
            "scored": bool(self.world.scored()),
            "robot": as_list(state.robot),
            "robot_velocity": as_list(state.robot_velocity),
            "ball": as_list(state.ball),
            "ball_velocity": as_list(state.ball_velocity),
            "defender": as_list(state.defender),
            "command": as_list(self.command),
            "plan": as_list(self.plan),
            "samples": as_list(self.samples),
            "speed": self.speed,
            "field": {"length": FIELD_LENGTH, "width": FIELD_WIDTH, "goal_width": GOAL_WIDTH},
        }

    def drive(self, body):
        linear = float(body.get("linear", 0.0))
        angular = float(body.get("angular", 0.0))
        if self.mode != "drive":
            raise ValueError(f'mode is {self.mode}; POST /mode {{"mode": "drive"}} first')
        self.drive_command = np.array(
            [np.clip(linear, -MAX_LINEAR, MAX_LINEAR), np.clip(angular, -MAX_ANGULAR, MAX_ANGULAR)]
        )
        self.last_command_time = time.monotonic()
        return {"command": as_list(self.drive_command)}

    def reset(self, body):
        scene = body.get("scene")
        seed = body.get("seed")
        if scene is not None and scene not in list_scenes():
            raise ValueError(f"unknown scene {scene!r}; scenes: {', '.join(list_scenes())}")
        folder = self.stop_recording()
        self.world.reset(scene, None if seed is None else int(seed))
        self.clear_episode()
        self.drive_command = np.zeros(2)
        if self.pilot is not None:
            self.pilot.reset(self.world.seed)
            self.plans_seen = 0
        return {"scene": self.world.scene_name, "seed": self.world.seed, "recorded": folder}

    def use_pilot(self, mode, pilot, checkpoint):
        """Switch mode.

        In policy mode, the stored checkpoint is the file the planner loaded, which for a run folder is its newest checkpoint. In the other modes it is None.
        """
        if pilot is not None:
            pilot.reset(self.world.seed)
        if mode == "policy":
            checkpoint = str(getattr(pilot.planner, "checkpoint_path", checkpoint))
        else:
            checkpoint = None
        self.mode, self.pilot, self.checkpoint, self.plans_seen = mode, pilot, checkpoint, 0
        self.clear_episode()
        return {"mode": mode, "checkpoint": checkpoint}

    def pause(self, body):
        self.paused = bool(body.get("paused", not self.paused))
        return {"paused": self.paused}

    def step(self, body):
        if not self.paused:
            raise ValueError("POST /step works while paused")
        self.tick()
        return {"time": round(self.world.time, 4)}

    def record(self, body):
        if body.get("on", True):
            if self.recorder is None:
                self.start_recording()
            return {"recording": True, "folder": str(self.recorder.folder)}
        return {"recording": False, "folder": self.stop_recording()}

    def set_speed(self, body):
        factor = float(body.get("factor", 1.0))
        if not 0.1 <= factor <= 20:
            raise ValueError("factor must be between 0.1 and 20")
        self.speed = factor
        return {"factor": factor}


class Handler(BaseHTTPRequestHandler):
    simulation = None

    def do_GET(self):
        url = urlparse(self.path)
        query = parse_qs(url.query)
        simulation = self.simulation
        try:
            if url.path == "/info":
                self.send_json(simulation.info())
            elif url.path == "/state":
                self.send_json(simulation.call(simulation.state))
            elif url.path == "/frame":
                width = int(query["width"][0]) if "width" in query else None
                height = int(query["height"][0]) if "height" in query else None
                self.send_bytes(
                    simulation.frame(query.get("camera", ["overhead"])[0], width, height),
                    "image/jpeg",
                )
            else:
                self.send_json({"ok": False, "error": f"no such path {url.path}"}, 404)
        except ValueError as error:
            self.send_json({"ok": False, "error": str(error)}, 400)

    def do_POST(self):
        simulation = self.simulation
        routes = {
            "/cmd": simulation.drive,
            "/reset": simulation.reset,
            "/pause": simulation.pause,
            "/step": simulation.step,
            "/record": simulation.record,
            "/speed": simulation.set_speed,
        }
        path = urlparse(self.path).path
        if path not in routes and path != "/mode":
            self.send_json({"ok": False, "error": f"no such path {path}"}, 404)
            return
        try:
            length = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(length) or b"{}")
            if not isinstance(body, dict):
                raise TypeError("the body must be a JSON object")
            if path == "/mode":
                # Loading a checkpoint takes seconds, so do it here. Only the switch itself runs on the sim thread.
                pilot = make_pilot(body.get("mode"), body.get("checkpoint"))
                reply = simulation.call(
                    simulation.use_pilot, body["mode"], pilot, body.get("checkpoint")
                )
            else:
                reply = simulation.call(routes[path], body)
            self.send_json({"ok": True, **reply})
        except (ValueError, TypeError) as error:
            self.send_json({"ok": False, "error": str(error)}, 400)

    def send_json(self, data, status=200):
        self.send_bytes(json.dumps(data).encode(), "application/json", status)

    def send_bytes(self, payload, content_type, status=200):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, format, *args):
        pass


def make_server(simulation, port=8765, host="127.0.0.1"):
    handler = type("SimulationHandler", (Handler,), {"simulation": simulation})
    return ThreadingHTTPServer((host, port), handler)


def stop_on_terminate(signal_number, frame):
    raise KeyboardInterrupt


def main():
    parser = argparse.ArgumentParser(description="Serve the live simulator to the viewer.")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--scene", default="kickoff")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--size", default="640x480", help="default frame size, WIDTHxHEIGHT")
    parser.add_argument("--mode", default="drive", choices=MODES)
    parser.add_argument("--checkpoint", default=None, help="flow checkpoint for policy mode")
    parser.add_argument(
        "--raw-root", default=str(RAW_ROOT), help="recordings go to <raw-root>/teleop"
    )
    parser.add_argument(
        "--runs", default=str(RUNS_ROOT), help="folder whose checkpoints /info lists"
    )
    arguments = parser.parse_args()
    width, height = (int(value) for value in arguments.size.split("x"))
    simulation = Simulation(
        arguments.scene,
        arguments.seed,
        size=(width, height),
        raw_root=arguments.raw_root,
        runs_root=arguments.runs,
    )
    pilot = make_pilot(arguments.mode, arguments.checkpoint)
    server = make_server(simulation, arguments.port)
    simulation.start()
    simulation.call(simulation.use_pilot, arguments.mode, pilot, arguments.checkpoint)
    signal.signal(signal.SIGTERM, stop_on_terminate)
    print(
        f"serving the sim on http://127.0.0.1:{server.server_address[1]} "
        f"({arguments.scene}, seed {arguments.seed}, {arguments.mode}); recordings go to "
        f"{simulation.raw_root / 'teleop'}",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        simulation.stop()
        server.server_close()


if __name__ == "__main__":
    main()
