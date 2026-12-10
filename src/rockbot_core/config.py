"""Load the configuration file that the command-line tools and every ROS node share."""

import math
from pathlib import Path

import numpy as np
import yaml

from .types import Limits


def load_config(path):
    try:
        cfg = yaml.safe_load(Path(path).read_text())
        field = cfg["field"]
        limits_from_config(cfg)
        ids, points = field["corner_ids"], field["corner_xy"]
        tags = cfg["tags"]
        robots = [tags["robot_id"]] + (
            [tags["defender_id"]] if tags.get("defender_id") is not None else []
        )
        if len(ids) != 4 or len(set(ids + robots)) != 4 + len(robots):
            raise ValueError("four corner IDs, the robot ID and the defender ID must all differ")
        import cv2

        size = len(
            cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, tags["dictionary"])).bytesList
        )
        if any(not 0 <= i < size for i in ids + robots):
            raise ValueError(f"tag IDs must be between 0 and {size - 1} for {tags['dictionary']}")
        from .geometry import field_homography

        field_homography(points, points)
        for key in ("ball", "goal"):
            from .perception import ColorRange

            ColorRange.from_dict(cfg[key])
        k = cfg["camera"]["matrix"]
        if k is not None:
            k = np.array(k)
            if k.shape != (3, 3) or not np.isfinite(k).all() or min(k[0, 0], k[1, 1]) <= 0:
                raise ValueError("invalid camera intrinsics")
        for value in (cfg["ball"]["radius"], cfg["tags"]["robot_height"]):
            if not math.isfinite(value) or value < 0:
                raise ValueError("heights must be finite and nonnegative")
        if cfg.get("front_camera") is not None:
            from .front_camera import FrontCamera

            FrontCamera(cfg)  # an optional block; missing keys take the defaults in front_camera.DEFAULTS
        return cfg
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError(f"incomplete field configuration: {exc}") from exc


def limits_from_config(cfg):
    return Limits(
        field_width=cfg["field"]["width"],
        field_height=cfg["field"]["height"],
        **{**cfg.get("limits", {}), "ball_radius": cfg["ball"]["radius"]},
    )
