"""Open the live world in MuJoCo's own viewer and drive the robot with the keyboard, like turtlebot3_teleop_key.

uv run mjpython -m rockbot_core.sim.view --scene kickoff --seed 0
uv run python -m rockbot_core.sim.view --dry-run      builds the world and runs the key handling and loop without opening a window

w / x   linear speed up / down by 0.01 m/s        a / d   angular speed up / down by 0.1 rad/s
s       stop                                      p       autopilot (the scripted expert) on or off
r       reset to the same start                   n       next seed
c       switch between a camera that follows the robot and a free camera
"""

import argparse
import time

import numpy as np

from rockbot_core.field import CONTROL_DT, MAX_ANGULAR, MAX_LINEAR
from rockbot_core.sim.world import World

LINEAR_STEP = 0.01
ANGULAR_STEP = 0.1


class Teleop:
    """Keeps track of the keys pressed. The viewer calls on_key from its own thread. The main loop reads this state and makes the changes to the world."""

    def __init__(self):
        self.linear = 0.0
        self.angular = 0.0
        self.autopilot = False
        self.follow = True
        self.reset_requested = False
        self.next_seed_requested = False

    def on_key(self, key):
        name = chr(key).lower() if 32 <= key < 127 else ""
        if name == "w":
            self.linear = min(self.linear + LINEAR_STEP, MAX_LINEAR)
        elif name == "x":
            self.linear = max(self.linear - LINEAR_STEP, -MAX_LINEAR)
        elif name == "a":
            self.angular = min(self.angular + ANGULAR_STEP, MAX_ANGULAR)
        elif name == "d":
            self.angular = max(self.angular - ANGULAR_STEP, -MAX_ANGULAR)
        elif name == "s":
            self.linear, self.angular = 0.0, 0.0
        elif name == "p":
            self.autopilot = not self.autopilot
        elif name == "r":
            self.reset_requested = True
        elif name == "n":
            self.next_seed_requested = True
        elif name == "c":
            self.follow = not self.follow


def make_pilot(seed):
    from rockbot_core.planners.scripted import ScriptedPlanner
    from rockbot_core.runner import Pilot

    pilot = Pilot(ScriptedPlanner())
    pilot.reset(seed)
    return pilot


def advance(world, teleop, pilot):
    """Run one control step: handle any requested reset, take the command from the keys or the autopilot, and step the world.

    Returns the pilot. It is created when the autopilot first turns on and thrown away on a reset.
    """
    if teleop.reset_requested or teleop.next_seed_requested:
        world.reset(seed=world.seed + 1 if teleop.next_seed_requested else None)
        teleop.reset_requested = teleop.next_seed_requested = False
        teleop.linear, teleop.angular = 0.0, 0.0
        world.set_overlay(None)
        pilot = None
    if teleop.autopilot:
        if pilot is None:
            pilot = make_pilot(world.seed)
        command, waypoints = pilot.act(world.state(), world.scan())
        world.set_overlay([waypoints])
    else:
        command = (teleop.linear, teleop.angular)
        world.set_overlay(None)
    world.step(float(command[0]), float(command[1]))
    return pilot


def follow_robot(camera, world):
    camera.type = world.chase.type
    camera.lookat[:] = world.chase.lookat
    camera.distance = world.chase.distance
    camera.azimuth = world.chase.azimuth
    camera.elevation = world.chase.elevation


def dry_run(world, teleop):
    import mujoco.viewer

    for keys in ("wwwww", "aaa", "d", "x", "s", "w" * 40, "d" * 40, "s"):
        for key in keys:
            teleop.on_key(ord(key.upper()))
        label = keys if len(keys) < 6 else f"{keys[0]} x {len(keys)}"
        print(
            f"keys {label:>6} -> linear {teleop.linear:+.2f} m/s, angular {teleop.angular:+.2f} rad/s"
        )
    teleop.on_key(ord("W"))
    teleop.on_key(ord("A"))
    pilot = None
    start = world.state().robot.copy()
    for _ in range(20):
        pilot = advance(world, teleop, pilot)
    print(
        f"1 s of teleop at ({teleop.linear:.2f}, {teleop.angular:.2f}): robot {np.round(start, 3)} -> "
        f"{np.round(world.state().robot, 3)}"
    )
    teleop.on_key(ord("P"))
    for _ in range(40):
        pilot = advance(world, teleop, pilot)
    print(
        f"2 s of autopilot: robot {np.round(world.state().robot, 3)}, ball {np.round(world.state().ball, 3)}, "
        f"{len(world.overlay)} plan drawn"
    )
    teleop.on_key(ord("N"))
    pilot = advance(world, teleop, pilot)
    print(f"n -> {world.scene_name} seed {world.seed}, autopilot {teleop.autopilot}")
    camera = mujoco.MjvCamera()
    follow_robot(camera, world)
    print(
        f"chase camera azimuth {camera.azimuth:.1f} deg, viewer has launch_passive: "
        f"{hasattr(mujoco.viewer, 'launch_passive')}"
    )
    print("dry run ok")


def main():
    parser = argparse.ArgumentParser(description="Drive the robot in the native MuJoCo viewer.")
    parser.add_argument("--scene", default="kickoff")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--dry-run", action="store_true", help="build the world and run the keys without a window"
    )
    arguments = parser.parse_args()
    world = World(arguments.scene, arguments.seed, cameras=())
    teleop = Teleop()
    print(
        f"{arguments.scene} seed {arguments.seed}: w/x linear, a/d angular, s stop, p autopilot, r reset, "
        f"n next seed, c camera"
    )
    if arguments.dry_run:
        dry_run(world, teleop)
        return

    import mujoco.viewer

    with mujoco.viewer.launch_passive(
        world.model, world.data, key_callback=teleop.on_key, show_left_ui=False, show_right_ui=False
    ) as viewer:
        # The viewer has its own shortcuts on these letters. Undo any display setting they toggle.
        flags = viewer.opt.flags.copy()
        render_flags = viewer.user_scn.flags.copy()
        pilot = None
        next_time = time.monotonic()
        while viewer.is_running():
            with viewer.lock():
                pilot = advance(world, teleop, pilot)
                viewer.user_scn.ngeom = 0
                world.draw_overlay(viewer.user_scn)
                viewer.opt.flags[:] = flags
                viewer.user_scn.flags[:] = render_flags
                if teleop.follow:
                    follow_robot(viewer.cam, world)
            viewer.sync()
            next_time += CONTROL_DT
            time.sleep(max(0.0, next_time - time.monotonic()))


if __name__ == "__main__":
    main()
