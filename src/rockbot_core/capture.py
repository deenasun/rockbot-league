"""Save camera snapshots for calibration. Needs no ROS, pose tracking or other lab code."""

import math
import uuid
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np


class CalibrationCapture:
    def __init__(self, output_dir, max_image_age=0.5):
        if not math.isfinite(max_image_age) or max_image_age <= 0:
            raise ValueError("max_image_age must be positive and finite")
        self.max_image_age = max_image_age
        session = datetime.now(timezone.utc).strftime("capture-%Y%m%dT%H%M%SZ")
        self.directory = Path(output_dir).expanduser() / f"{session}-{uuid.uuid4().hex}"
        self.directory.mkdir(parents=True, exist_ok=False)
        self.frame = None
        self.reason = "no camera image received"
        self.latest_stamp = -math.inf
        self.received_at = None
        self.saved_stamp = None
        self.count = 0

    def invalidate(self, reason):
        self.frame = None
        self.reason = reason

    def observe(self, frame, stamp, received_at):
        self.invalidate("invalid camera image")
        if not math.isfinite(stamp) or stamp <= self.latest_stamp:
            raise ValueError("camera timestamp must be finite and increasing")
        if not math.isfinite(received_at):
            raise ValueError("image receipt time must be finite")
        if (
            not isinstance(frame, np.ndarray)
            or frame.dtype != np.uint8
            or frame.ndim != 3
            or frame.shape[2] != 3
            or frame.size == 0
        ):
            raise ValueError("expected a nonempty uint8 BGR image")
        self.frame = frame.copy()
        self.latest_stamp = stamp
        self.received_at = received_at
        self.reason = ""

    def save(self, now, monotonic_now):
        if self.frame is None:
            raise ValueError(self.reason)
        # for age in (now - self.latest_stamp, monotonic_now - self.received_at):
        #     if not math.isfinite(age) or not 0 <= age <= self.max_image_age:
        #         raise ValueError(
        #             "camera image is stale or from the future; check camera and clocks"
        #         )
        if self.saved_stamp == self.latest_stamp:
            raise ValueError("this camera frame was already saved; wait for a new image")
        ok, encoded = cv2.imencode(".png", self.frame)
        if not ok:
            raise ValueError("could not encode calibration image")
        path = self.directory / f"frame_{self.count:04d}.png"
        created = False
        try:
            with path.open("xb") as output:
                created = True
                output.write(encoded.tobytes())
        except (OSError, KeyboardInterrupt):
            # Delete only the half-written file from this attempt, never an image that was already there.
            if created:
                path.unlink(missing_ok=True)
            raise
        self.saved_stamp = self.latest_stamp
        self.count += 1
        return path
