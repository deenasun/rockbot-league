"""Build the MuJoCo model (MJCF) of the field, the goal, the ball and the two TurtleBot3 Burgers out of simple shapes.

This works like xacro does for a URDF: the model is generated in code, so every size comes from rockbot_core/field.py.

    uv run python -m rockbot_core.sim.model     writes rockbot_core/sim/assets/rockbot.xml and assets/textures/*.png
"""

import itertools
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from rockbot_core.field import (
    BALL_RADIUS,
    CORNER_TAG_IDS,
    CORNER_TAG_POSITIONS,
    CORNER_TAG_SIZE,
    DEFENDER_TAG_ID,
    FIELD_LENGTH,
    FIELD_WIDTH,
    GOAL_DEPTH,
    GOAL_WIDTH,
    LIDAR_X,
    MAX_ANGULAR,
    MAX_LINEAR,
    PHYSICS_DT,
    ROBOT_TAG_HEIGHT,
    ROBOT_TAG_ID,
    ROBOT_TAG_SIZE,
    TAG_DICTIONARY,
    WALL_HEIGHT,
    WHEEL_RADIUS,
    WHEEL_SEPARATION,
)

ASSETS = Path(__file__).parent / "assets"
MODEL_PATH = ASSETS / "rockbot.xml"

HALF_LENGTH = FIELD_LENGTH / 2
HALF_WIDTH = FIELD_WIDTH / 2
WALL_THICKNESS = 0.02
GOAL_HEIGHT = 0.15
POST_RADIUS = 0.012
NET_THICKNESS = 0.004
MAT_HALF_SIZE = (1.30, 0.90)
MAT_PIXELS_PER_METER = 500
TAPE_WIDTH = 0.024
CENTER_CIRCLE_RADIUS = 0.25
GOAL_BOX_DEPTH = 0.25
GOAL_BOX_WIDTH = 0.80
TAG_CELLS = 6  # A 4x4 ArUco marker is 6 cells wide, counting its black border.
TAG_QUIET_CELLS = 1  # White border on each side.
TAG_CELL_PIXELS = 32

CONTACT_TIME_CONSTANT = (
    0.01  # Stiffer than the default 0.02, so a fast ball sinks less than a millimeter into a wall.
)
BALL_MASS = 0.03
BALL_ROLLING_FRICTION = 0.0006

# The Burger in its own frame: the origin is on the floor midway between the wheels, and x points forward.
BODY_X = LIDAR_X  # The body and the LiDAR share a center.
HULL_HALF_SIZE = (0.070, 0.070, 0.0715)
HULL_Z = 0.080
PLATE_HALF = 0.069
PLATE_HEIGHTS = (0.013, 0.058, 0.098, 0.138)
STANDOFF_OFFSET = 0.058
CASTER_X = -0.081
CASTER_RADIUS = 0.010
WHEEL_HALF_WIDTH = 0.009
WHEEL_SPEED_LIMIT = max(MAX_LINEAR, MAX_ANGULAR * WHEEL_SEPARATION / 2) / WHEEL_RADIUS
WHEEL_GAIN = 0.05
WHEEL_TORQUE = 0.6
LIDAR_HEIGHT = 0.182
LIDAR_RADIUS = 0.034
LIDAR_TOP = 0.1925
IMU_HEIGHT = 0.078
CAMERA_POSITION = (0.045, 0.0, 0.125)
CAMERA_TILT = np.radians(15)
CAMERA_FOVY = 48.8  # Raspberry Pi Camera v2.
GUIDE_APEX_X = 0.045
GUIDE_TIP = (0.100, 0.075)
GUIDE_HALF_THICKNESS = 0.003
GUIDE_Z = (0.012, 0.062)

OVERHEAD_HEIGHT = 2.25
OVERHEAD_FOVY = 43.3  # Logitech C922 in a 4:3 mode.
BROADCAST_POSITION = (0.07, -2.45, 1.55)
BROADCAST_TARGET = (0.0, -0.12, 0.0)
BROADCAST_FOVY = 40.0
GOAL_CAMERA_POSITION = (2.05, 0.0, 1.05)
GOAL_CAMERA_TARGET = (0.46, 0.0, 0.0)
GOAL_CAMERA_FOVY = 47.0

MAT_COLOR = (88, 112, 94)
MAT_BORDER_COLOR = (70, 88, 76)
TAPE_COLOR = (236, 236, 228)
WALL_RGBA = (0.88, 0.87, 0.83, 1)
POST_RGBA = (0.96, 0.96, 0.96, 1)
PLATE_RGBA = (0.13, 0.13, 0.14, 1)
DARK_RGBA = (0.07, 0.07, 0.08, 1)
METAL_RGBA = (0.72, 0.72, 0.74, 1)
TIRE_RGBA = (0.05, 0.05, 0.05, 1)
HUB_RGBA = (0.55, 0.56, 0.58, 1)
STRIPE_RGBA = (0.92, 0.92, 0.92, 1)
GUIDE_RGBA = (0.74, 0.75, 0.77, 1)
BALL_RGBA = (1.0, 0.42, 0.05, 1)
ROBOT_TOP_RGBA = (0.12, 0.33, 0.85, 1)
DEFENDER_TOP_RGBA = (0.85, 0.14, 0.12, 1)

VISUAL = {"contype": 0, "conaffinity": 0, "group": 1}


def number(value):
    return f"{float(value):.6g}"


def element(tag, **values):
    parts = []
    for key, value in values.items():
        if isinstance(value, str):
            text = value
        elif np.ndim(value) > 0:
            text = " ".join(number(item) for item in np.ravel(value))
        else:
            text = number(value)
        parts.append(f'{key}="{text}"')
    return f"<{tag} {' '.join(parts)}/>"


def indent(lines, depth=1):
    return ["  " * depth + line for line in lines]


def look_at(position, target):
    """Return the MuJoCo xyaxes for a camera at position that looks at target, with the top of the image toward +z."""
    forward = np.subtract(target, position)
    forward = forward / np.linalg.norm(forward)
    right = np.cross(forward, [0.0, 0.0, 1.0])
    right = right / np.linalg.norm(right)
    up = np.cross(right, forward)
    return np.concatenate([right, up])


def tag_half_size(marker_size):
    """Return half the width of a marker's plate, which is the black marker plus its white border."""
    return marker_size * (TAG_CELLS + 2 * TAG_QUIET_CELLS) / TAG_CELLS / 2


def field_xml():
    lines = [
        element(
            "light",
            name="key",
            type="directional",
            castshadow="true",
            pos=(1.0, -1.6, 3.0),
            dir=(-0.25, 0.42, -0.87),
            diffuse=(0.70, 0.68, 0.64),
            specular=(0.15, 0.15, 0.15),
        ),
        element(
            "light",
            name="fill",
            type="directional",
            castshadow="false",
            pos=(-1.2, 1.4, 3.0),
            dir=(0.30, -0.35, -0.89),
            diffuse=(0.30, 0.31, 0.33),
            specular=(0, 0, 0),
        ),
        element(
            "geom",
            name="floor",
            type="plane",
            size=(5, 5, 0.25),
            material="floor",
            condim=1,
            friction=(0.9, 0.005, 0.0001),
        ),
        element(
            "geom",
            name="mat",
            type="plane",
            size=(*MAT_HALF_SIZE, 0.1),
            pos=(0, 0, 0.0005),
            material="mat",
            **VISUAL,
        ),
    ]
    piece_half = (HALF_WIDTH + WALL_THICKNESS - GOAL_WIDTH / 2) / 2
    piece_center = GOAL_WIDTH / 2 + piece_half
    walls = [
        (
            "wall_back",
            (-HALF_LENGTH - WALL_THICKNESS / 2, 0),
            (WALL_THICKNESS / 2, HALF_WIDTH + WALL_THICKNESS),
        ),
        (
            "wall_left",
            (0, HALF_WIDTH + WALL_THICKNESS / 2),
            (HALF_LENGTH + WALL_THICKNESS, WALL_THICKNESS / 2),
        ),
        (
            "wall_right",
            (0, -HALF_WIDTH - WALL_THICKNESS / 2),
            (HALF_LENGTH + WALL_THICKNESS, WALL_THICKNESS / 2),
        ),
        (
            "wall_front_left",
            (HALF_LENGTH + WALL_THICKNESS / 2, piece_center),
            (WALL_THICKNESS / 2, piece_half),
        ),
        (
            "wall_front_right",
            (HALF_LENGTH + WALL_THICKNESS / 2, -piece_center),
            (WALL_THICKNESS / 2, piece_half),
        ),
    ]
    for name, (x, y), (half_x, half_y) in walls:
        lines.append(
            element(
                "geom",
                name=name,
                type="box",
                pos=(x, y, WALL_HEIGHT / 2),
                size=(half_x, half_y, WALL_HEIGHT / 2),
                rgba=WALL_RGBA,
                friction=(0.3, 0.005, 0.0001),
            )
        )
    half = tag_half_size(CORNER_TAG_SIZE)
    for tag_id, (x, y) in zip(CORNER_TAG_IDS, CORNER_TAG_POSITIONS):
        lines.append(
            element(
                "geom",
                name=f"tag_{tag_id}",
                type="plane",
                size=(half, half, 0.05),
                pos=(x, y, 0.001),
                material=f"tag_{tag_id}",
                **VISUAL,
            )
        )
    lines += [
        element(
            "camera",
            name="overhead",
            pos=(0, 0, OVERHEAD_HEIGHT),
            xyaxes=(1, 0, 0, 0, 1, 0),
            fovy=OVERHEAD_FOVY,
        ),
        element(
            "camera",
            name="broadcast",
            pos=BROADCAST_POSITION,
            xyaxes=look_at(BROADCAST_POSITION, BROADCAST_TARGET),
            fovy=BROADCAST_FOVY,
        ),
        element(
            "camera",
            name="goal",
            pos=GOAL_CAMERA_POSITION,
            xyaxes=look_at(GOAL_CAMERA_POSITION, GOAL_CAMERA_TARGET),
            fovy=GOAL_CAMERA_FOVY,
        ),
    ]
    return lines


def goal_xml():
    post_x = HALF_LENGTH + POST_RADIUS
    post_y = GOAL_WIDTH / 2 + POST_RADIUS
    back_x = HALF_LENGTH + GOAL_DEPTH + NET_THICKNESS / 2
    lines = []
    for side, sign in (("left", 1), ("right", -1)):
        lines += [
            element(
                "geom",
                name=f"goal_post_{side}",
                type="cylinder",
                size=(POST_RADIUS, GOAL_HEIGHT / 2),
                pos=(post_x, sign * post_y, GOAL_HEIGHT / 2),
                rgba=POST_RGBA,
            ),
            element(
                "geom",
                name=f"goal_net_{side}",
                type="box",
                material="net",
                friction=(0.6, 0.005, 0.0001),
                pos=(
                    HALF_LENGTH + GOAL_DEPTH / 2,
                    sign * (GOAL_WIDTH / 2 + NET_THICKNESS / 2),
                    GOAL_HEIGHT / 2,
                ),
                size=(GOAL_DEPTH / 2, NET_THICKNESS / 2, GOAL_HEIGHT / 2),
            ),
            element(
                "geom",
                type="cylinder",
                size=(0.006,),
                fromto=(back_x, sign * post_y, 0, back_x, sign * post_y, GOAL_HEIGHT),
                rgba=POST_RGBA,
                **VISUAL,
            ),
            element(
                "geom",
                type="cylinder",
                size=(0.006,),
                fromto=(post_x, sign * post_y, GOAL_HEIGHT, back_x, sign * post_y, GOAL_HEIGHT),
                rgba=POST_RGBA,
                **VISUAL,
            ),
        ]
    lines += [
        element(
            "geom",
            name="goal_net_back",
            type="box",
            material="net",
            friction=(0.6, 0.005, 0.0001),
            pos=(back_x, 0, GOAL_HEIGHT / 2),
            size=(NET_THICKNESS / 2, post_y, GOAL_HEIGHT / 2),
        ),
        element(
            "geom",
            name="goal_crossbar",
            type="cylinder",
            size=(0.01,),
            fromto=(post_x, -post_y, GOAL_HEIGHT, post_x, post_y, GOAL_HEIGHT),
            rgba=POST_RGBA,
            **VISUAL,
        ),
        element(
            "geom",
            type="cylinder",
            size=(0.006,),
            fromto=(back_x, -post_y, GOAL_HEIGHT, back_x, post_y, GOAL_HEIGHT),
            rgba=POST_RGBA,
            **VISUAL,
        ),
    ]
    return lines


def ball_xml():
    return [
        f'<body name="ball" pos="0 0 {number(BALL_RADIUS)}">',
        "  " + element("freejoint", name="ball"),
        "  "
        + element(
            "geom",
            name="ball",
            type="sphere",
            size=(BALL_RADIUS,),
            mass=BALL_MASS,
            rgba=BALL_RGBA,
            condim=6,
            friction=(0.3, 0.005, BALL_ROLLING_FRICTION),
        ),
        "</body>",
    ]


def wheel_visual_xml(position):
    return [
        element(
            "geom",
            type="cylinder",
            size=(WHEEL_RADIUS, WHEEL_HALF_WIDTH),
            pos=position,
            zaxis=(0, 1, 0),
            rgba=TIRE_RGBA,
            **VISUAL,
        ),
        element(
            "geom",
            type="cylinder",
            size=(0.019, WHEEL_HALF_WIDTH + 0.0005),
            pos=position,
            zaxis=(0, 1, 0),
            rgba=HUB_RGBA,
            **VISUAL,
        ),
        element(
            "geom",
            type="box",
            size=(0.017, WHEEL_HALF_WIDTH + 0.001, 0.0025),
            pos=position,
            rgba=STRIPE_RGBA,
            **VISUAL,
        ),
    ]


def guide_xml(name):
    """Build the 3D-printed ball guide: a shallow V that opens forward and holds the ball while the robot pushes it."""
    z_center = (GUIDE_Z[0] + GUIDE_Z[1]) / 2
    z_half = (GUIDE_Z[1] - GUIDE_Z[0]) / 2
    tip_x, tip_y = GUIDE_TIP
    arm_half = np.hypot(tip_x - GUIDE_APEX_X, tip_y) / 2
    lines = [
        element(
            "geom",
            name=f"{name}_guide_mount",
            type="box",
            size=(0.008, 0.02, 0.003),
            pos=(GUIDE_APEX_X - 0.006, 0, PLATE_HEIGHTS[0]),
            rgba=GUIDE_RGBA,
            **VISUAL,
        ),
    ]
    for side, sign in (("left", 1), ("right", -1)):
        angle = np.arctan2(sign * tip_y, tip_x - GUIDE_APEX_X)
        center = ((GUIDE_APEX_X + tip_x) / 2, sign * tip_y / 2, z_center)
        lines.append(
            element(
                "geom",
                name=f"{name}_guide_{side}",
                type="box",
                size=(arm_half, GUIDE_HALF_THICKNESS, z_half),
                pos=center,
                euler=(0, 0, angle),
                rgba=GUIDE_RGBA,
                friction=(0.3, 0.005, 0.0001),
            )
        )
    return lines


def burger_xml(name, top_rgba, tag_id, driven):
    """Build one TurtleBot3 Burger.

    The robot we control gets wheel joints, sensors, a camera and the ball guide. The defender is a mocap body, which means it has no physics of its own and stays wherever the code puts it.
    """
    if driven:
        lines = [
            f'<body name="{name}" pos="0 0 0">',
            "  " + element("freejoint", name=name),
            "  "
            + element(
                "inertial", pos=(BODY_X, 0, 0.075), mass=0.85, diaginertia=(0.0030, 0.0030, 0.0028)
            ),
        ]
    else:
        lines = [f'<body name="{name}" mocap="true" pos="0 0 -2">']
    body = [
        element(
            "geom",
            name=f"{name}_hull",
            type="box",
            size=HULL_HALF_SIZE,
            pos=(BODY_X, 0, HULL_Z),
            group=3,
            rgba=PLATE_RGBA,
            friction=(0.3, 0.005, 0.0001),
        ),
        element(
            "geom",
            name=f"{name}_caster",
            type="sphere",
            size=(CASTER_RADIUS,),
            pos=(CASTER_X, 0, CASTER_RADIUS),
            condim=1,
            rgba=METAL_RGBA,
        ),
    ]
    for index, height in enumerate(PLATE_HEIGHTS):
        rgba = top_rgba if index == len(PLATE_HEIGHTS) - 1 else PLATE_RGBA
        body.append(
            element(
                "geom",
                name=f"{name}_plate_{index}",
                type="box",
                size=(PLATE_HALF, PLATE_HALF, 0.0015),
                pos=(BODY_X, 0, height),
                rgba=rgba,
                **VISUAL,
            )
        )
    for lower, upper in itertools.pairwise(PLATE_HEIGHTS):
        for dx in (-STANDOFF_OFFSET, STANDOFF_OFFSET):
            for dy in (-STANDOFF_OFFSET, STANDOFF_OFFSET):
                body.append(
                    element(
                        "geom",
                        type="cylinder",
                        size=(0.003, (upper - lower) / 2),
                        pos=(BODY_X + dx, dy, (upper + lower) / 2),
                        rgba=METAL_RGBA,
                        **VISUAL,
                    )
                )
    tag_half = tag_half_size(ROBOT_TAG_SIZE)
    body += [
        element(
            "geom",
            type="box",
            size=(0.023, 0.017, 0.017),
            pos=(0, 0.052, WHEEL_RADIUS),
            rgba=DARK_RGBA,
            **VISUAL,
        ),
        element(
            "geom",
            type="box",
            size=(0.023, 0.017, 0.017),
            pos=(0, -0.052, WHEEL_RADIUS),
            rgba=DARK_RGBA,
            **VISUAL,
        ),
        element(
            "geom",
            type="box",
            size=(0.028, 0.034, 0.009),
            pos=(-0.06, 0, 0.0245),
            rgba=(0.25, 0.27, 0.32, 1),
            **VISUAL,
        ),
        element(
            "geom",
            type="box",
            size=(0.05, 0.05, 0.003),
            pos=(BODY_X, 0, 0.0625),
            rgba=(0.08, 0.32, 0.28, 1),
            **VISUAL,
        ),
        element(
            "geom",
            type="box",
            size=(0.043, 0.028, 0.003),
            pos=(BODY_X, 0, 0.1025),
            rgba=(0.10, 0.45, 0.20, 1),
            **VISUAL,
        ),
        element(
            "geom",
            name=f"{name}_lidar_base",
            type="box",
            size=(0.035, 0.045, 0.009),
            pos=(BODY_X, 0, PLATE_HEIGHTS[-1] + 0.0105),
            rgba=DARK_RGBA,
            **VISUAL,
        ),
        element(
            "geom",
            name=f"{name}_lidar",
            type="cylinder",
            size=(LIDAR_RADIUS, 0.0175),
            pos=(BODY_X, 0, 0.175),
            rgba=(0.16, 0.16, 0.17, 1),
            **VISUAL,
        ),
        element(
            "geom",
            type="cylinder",
            size=(0.003,),
            fromto=(-0.012, 0, LIDAR_TOP, -0.012, 0, ROBOT_TAG_HEIGHT - 0.003),
            rgba=METAL_RGBA,
            **VISUAL,
        ),
        # Turned so the marker's top edge faces the robot's front (+x).
        element(
            "geom",
            name=f"{name}_tag",
            type="box",
            size=(tag_half, tag_half, 0.0015),
            pos=(0, 0, ROBOT_TAG_HEIGHT - 0.0015),
            euler=(0, 0, -np.pi / 2),
            material=f"tag_{tag_id}",
            **VISUAL,
        ),
    ]
    if driven:
        body += [
            element(
                "site",
                name="lidar",
                pos=(BODY_X, 0, LIDAR_HEIGHT),
                size=(0.005,),
                rgba=(1, 0, 0, 0),
            ),
            element(
                "site", name="imu", pos=(BODY_X, 0, IMU_HEIGHT), size=(0.005,), rgba=(0, 1, 0, 0)
            ),
            element(
                "camera",
                name="onboard",
                pos=CAMERA_POSITION,
                fovy=CAMERA_FOVY,
                xyaxes=(0, -1, 0, np.sin(CAMERA_TILT), 0, np.cos(CAMERA_TILT)),
            ),
            element(
                "geom",
                type="box",
                size=(0.004, 0.0125, 0.0125),
                pos=(CAMERA_POSITION[0] - 0.006, 0, CAMERA_POSITION[2]),
                rgba=DARK_RGBA,
                **VISUAL,
            ),
        ]
        body += guide_xml(name)
        for side, sign in (("left", 1), ("right", -1)):
            wheel_y = number(sign * WHEEL_SEPARATION / 2)
            body += [
                f'<body name="{name}_{side}_wheel" pos="0 {wheel_y} {number(WHEEL_RADIUS)}">',
                "  "
                + element(
                    "joint",
                    name=f"{name}_{side}_wheel",
                    type="hinge",
                    axis=(0, 1, 0),
                    damping=0.0001,
                    armature=0.0002,
                ),
                "  "
                + element(
                    "inertial", pos=(0, 0, 0), mass=0.0285, diaginertia=(8.5e-6, 1.55e-5, 8.5e-6)
                ),
                "  "
                + element(
                    "geom",
                    name=f"{name}_{side}_tire",
                    type="ellipsoid",
                    size=(WHEEL_RADIUS, WHEEL_HALF_WIDTH, WHEEL_RADIUS),
                    group=3,
                    rgba=TIRE_RGBA,
                    friction=(1.0, 0.005, 0.0001),
                ),
            ]
            body += indent(wheel_visual_xml((0, 0, 0)))
            body.append("</body>")
    else:
        for side, sign in (("left", 1), ("right", -1)):
            position = (0, sign * WHEEL_SEPARATION / 2, WHEEL_RADIUS)
            body.append(
                element(
                    "geom",
                    name=f"{name}_{side}_tire",
                    type="cylinder",
                    size=(WHEEL_RADIUS, WHEEL_HALF_WIDTH),
                    pos=position,
                    zaxis=(0, 1, 0),
                    group=3,
                    rgba=TIRE_RGBA,
                )
            )
            body += wheel_visual_xml(position)
    return lines + indent(body) + ["</body>"]


def model_xml():
    textures = [
        element(
            "texture",
            name="skybox",
            type="skybox",
            builtin="gradient",
            rgb1=(0.66, 0.70, 0.74),
            rgb2=(0.20, 0.22, 0.25),
            width=512,
            height=512,
        ),
        element(
            "texture",
            name="floor",
            type="2d",
            builtin="checker",
            rgb1=(0.47, 0.46, 0.44),
            rgb2=(0.43, 0.42, 0.40),
            mark="edge",
            markrgb=(0.38, 0.37, 0.35),
            width=512,
            height=512,
        ),
        element(
            "material",
            name="floor",
            texture="floor",
            texrepeat=(1.64, 1.64),
            texuniform="true",
            reflectance=0.03,
        ),
        element("texture", name="mat", type="2d", file="textures/field_mat.png"),
        element(
            "material",
            name="mat",
            texture="mat",
            texrepeat=(1, 1),
            texuniform="false",
            specular=0.1,
            shininess=0.1,
        ),
        element(
            "texture",
            name="net",
            type="2d",
            builtin="checker",
            rgb1=(0.6, 0.6, 0.6),
            rgb2=(0.6, 0.6, 0.6),
            mark="edge",
            markrgb=(0.98, 0.98, 0.98),
            width=64,
            height=64,
        ),
        element(
            "material",
            name="net",
            texture="net",
            texrepeat=(40, 40),
            texuniform="true",
            rgba=(1, 1, 1, 0.45),
        ),
    ]
    for tag_id in (*CORNER_TAG_IDS, ROBOT_TAG_ID, DEFENDER_TAG_ID):
        textures += [
            element(
                "texture", name=f"tag_{tag_id}", type="2d", file=f"textures/aruco_{tag_id}.png"
            ),
            element("material", name=f"tag_{tag_id}", texture=f"tag_{tag_id}", specular=0.05),
        ]
    lines = [
        '<mujoco model="rockbot">',
        "  <!-- generated by python -m rockbot_core.sim.model; edit model.py, not this file -->",
        "  " + element("compiler", angle="radian", autolimits="true"),
        "  "
        + element(
            "option", timestep=PHYSICS_DT, integrator="implicitfast", cone="elliptic", impratio=10
        ),
        "  " + element("statistic", center=(0, 0, 0.1), extent=1.6),
        "  <default>",
        "    " + element("geom", solref=(CONTACT_TIME_CONSTANT, 1)),
        "  </default>",
        "  <visual>",
        "    " + element("global", offwidth=1280, offheight=960, azimuth=90, elevation=-35),
        "    " + element("quality", shadowsize=4096, offsamples=4),
        "    "
        + element(
            "headlight",
            ambient=(0.24, 0.24, 0.24),
            diffuse=(0.25, 0.25, 0.25),
            specular=(0.05, 0.05, 0.05),
        ),
        "    " + element("map", znear=0.005, zfar=40, haze=0.3),
        "  </visual>",
        "  <asset>",
        *indent(textures, 2),
        "  </asset>",
        "  <worldbody>",
        *indent(field_xml(), 2),
        *indent(goal_xml(), 2),
        *indent(ball_xml(), 2),
        *indent(burger_xml("robot", ROBOT_TOP_RGBA, ROBOT_TAG_ID, driven=True), 2),
        *indent(burger_xml("defender", DEFENDER_TOP_RGBA, DEFENDER_TAG_ID, driven=False), 2),
        "  </worldbody>",
        "  <actuator>",
        "    "
        + element(
            "velocity",
            name="left_wheel",
            joint="robot_left_wheel",
            kv=WHEEL_GAIN,
            ctrlrange=(-WHEEL_SPEED_LIMIT, WHEEL_SPEED_LIMIT),
            forcerange=(-WHEEL_TORQUE, WHEEL_TORQUE),
        ),
        "    "
        + element(
            "velocity",
            name="right_wheel",
            joint="robot_right_wheel",
            kv=WHEEL_GAIN,
            ctrlrange=(-WHEEL_SPEED_LIMIT, WHEEL_SPEED_LIMIT),
            forcerange=(-WHEEL_TORQUE, WHEEL_TORQUE),
        ),
        "  </actuator>",
        "  <sensor>",
        "    " + element("gyro", name="gyro", site="imu"),
        "    " + element("accelerometer", name="accelerometer", site="imu"),
        "  </sensor>",
        "</mujoco>",
    ]
    return "\n".join(lines) + "\n"


def draw_mat():
    """Draw the field mat texture: gray-green with white tape for the center line, center circle and spot, the goal box and the goal line.

    The image's right is field +x and its top is field +y, which is how MuJoCo places a texture on a plane.
    """
    width = round(2 * MAT_HALF_SIZE[0] * MAT_PIXELS_PER_METER)
    height = round(2 * MAT_HALF_SIZE[1] * MAT_PIXELS_PER_METER)
    image = Image.new("RGB", (width, height), MAT_BORDER_COLOR)
    draw = ImageDraw.Draw(image)

    def pixel(x, y):
        return (
            (x + MAT_HALF_SIZE[0]) * MAT_PIXELS_PER_METER,
            (MAT_HALF_SIZE[1] - y) * MAT_PIXELS_PER_METER,
        )

    def tape(start, end):
        draw.line([pixel(*start), pixel(*end)], fill=TAPE_COLOR, width=tape_pixels)

    tape_pixels = round(TAPE_WIDTH * MAT_PIXELS_PER_METER)
    draw.rectangle(
        [pixel(-HALF_LENGTH, HALF_WIDTH), pixel(HALF_LENGTH, -HALF_WIDTH)], fill=MAT_COLOR
    )
    draw.rectangle(
        [pixel(HALF_LENGTH, GOAL_WIDTH / 2), pixel(HALF_LENGTH + GOAL_DEPTH, -GOAL_WIDTH / 2)],
        fill=MAT_COLOR,
    )
    tape((0, -HALF_WIDTH), (0, HALF_WIDTH))
    radius = CENTER_CIRCLE_RADIUS
    draw.ellipse(
        [pixel(-radius, radius), pixel(radius, -radius)], outline=TAPE_COLOR, width=tape_pixels
    )
    spot = 0.015
    draw.ellipse([pixel(-spot, spot), pixel(spot, -spot)], fill=TAPE_COLOR)
    box_x = HALF_LENGTH - GOAL_BOX_DEPTH
    box_y = GOAL_BOX_WIDTH / 2
    tape((box_x, -box_y), (box_x, box_y))
    tape((box_x, box_y), (HALF_LENGTH, box_y))
    tape((box_x, -box_y), (HALF_LENGTH, -box_y))
    tape((HALF_LENGTH, -GOAL_WIDTH / 2), (HALF_LENGTH, GOAL_WIDTH / 2))
    return image


def draw_tag(tag_id):
    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, TAG_DICTIONARY))
    marker = cv2.aruco.generateImageMarker(dictionary, tag_id, TAG_CELLS * TAG_CELL_PIXELS)
    border = TAG_QUIET_CELLS * TAG_CELL_PIXELS
    image = np.full((marker.shape[0] + 2 * border, marker.shape[1] + 2 * border), 255, np.uint8)
    image[border:-border, border:-border] = marker
    return Image.fromarray(image).convert("RGB")


def write_assets():
    textures = ASSETS / "textures"
    textures.mkdir(parents=True, exist_ok=True)
    draw_mat().save(textures / "field_mat.png", optimize=True)
    for tag_id in (*CORNER_TAG_IDS, ROBOT_TAG_ID, DEFENDER_TAG_ID):
        draw_tag(tag_id).save(textures / f"aruco_{tag_id}.png", optimize=True)
    MODEL_PATH.write_text(model_xml())
    return MODEL_PATH


if __name__ == "__main__":
    print(f"wrote {write_assets()}")
