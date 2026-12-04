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
        if len(ids) != 4 or len(set(ids)) != 4 or cfg["tags"]["robot_id"] in ids:
            raise ValueError("four distinct corner IDs and a separate robot ID required")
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
        return cfg
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError(f"incomplete field configuration: {exc}") from exc


def limits_from_config(cfg):
    return Limits(
        field_width=cfg["field"]["width"],
        field_height=cfg["field"]["height"],
        **{**cfg.get("limits", {}), "ball_radius": cfg["ball"]["radius"]},
    )
