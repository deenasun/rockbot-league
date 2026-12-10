"""Find the ball in the robot's own front camera and say where it sits relative to the robot's nose.

The overhead camera knows the ball relative to the robot only as the difference of two estimates, the ball's position and the tag's pose, so a tag offset or heading error
lands directly on it, and up close the robot hides the ball from it. On Lemon (Dec 9) the ball kept riding a corner of the V or ending up beside the robot while the tracker
put it in the middle. The front camera sits in the V and measures the ball's direction from the nose directly.

The direction comes from where the ball's outline sits in the image and the distance from how big it looks, given the ball's real radius. The lens is about 3 cm off the
floor, level with the ball's center, so projecting onto the ground plane would divide by almost nothing.

Each point of the ball's outline is a ray that grazes the ball, so all of them make the same angle with the ray to the ball's center: the outline is a cone. Fitting that
cone gives the center's direction and the ball's angular radius together, stays exact away from the image center, where the outline is an ellipse rather than a circle,
and still works when the ball runs off the edge of the frame, as it does when it sits in the V a few centimeters from the lens.
"""

import math
from dataclasses import dataclass

import cv2
import numpy as np

from .perception import ColorRange, color_mask

# Used when the field config has no front_camera block, or leaves a key out. Every number is a guess from a photo of Lemon: measure them (docs/lab-runbook.md, "Front camera").
DEFAULTS = {
    "image_size": [320, 180],  # the size a calibrated matrix is for; without one, any size works
    "matrix": None,  # 3x3 intrinsics from a calibration; None works them out from horizontal_fov
    "distortion": [0.0, 0.0, 0.0, 0.0, 0.0],
    "horizontal_fov": 70.0,  # degrees across the image; the C922's in a 16:9 mode such as 320x180 (its 4:3 modes crop the sides)
    "position": [0.07, 0.0, 0.03],  # the lens from the middle of the wheel axle: [forward, left, up], meters
    "yaw": 0.0,  # degrees the lens points left of the robot's nose
    "pitch": 0.0,  # degrees the lens points down from level
    "lower": None,  # the ball's HSV range for this camera, if its light or white balance needs one; None uses the ball block's
    "upper": None,
}
MIN_RADIUS = 3.0  # pixels: a ball that looks smaller gives too rough a distance (one pixel is a third of it)
EDGE_BIAS = 0.5  # pixels: the outline runs through the outermost ball pixels' centers, half a pixel inside the true edge (in the sim this cuts the distance error at 0.5 to 0.8 m from 2 cm to 0.1 cm)
MIN_EDGE_POINTS = 10  # outline points away from the image border needed to fit the ball
MIN_ARC = 4  # twelfths of the ball's outline that must be in view; a shorter arc fixes its size poorly
ROUNDNESS = 0.12  # most RMS misfit of the outline, as a share of the ball's angular radius, for a round blob
KEEP = 0.7  # least share of the outline that must fit the cone; a ball with a notch or a shadow loses a few points, a strip or a blotch loses many
MAX_RANGE = 1.5  # meters from the lens: farther, the ball is a few pixels across and its distance is a guess
HEIGHT_TOLERANCE = (0.04, 0.1)  # the ball's center may sit 4 cm plus 10% of its distance from where a ball on the floor would; anything else is not on the floor
SAME_BALL = 0.1  # meters: blobs this close to the biggest are pieces of it; one farther away makes the frame ambiguous
FILLED = 0.5  # share of the frame that a blob with no outline left to fit must cover to count as the ball against the lens


@dataclass(frozen=True)
class FrontBall:
    """The ball as one front-camera frame shows it."""

    forward: float  # meters ahead of the middle of the wheel axle
    left: float  # meters left of it
    distance: float  # meters from the lens to the ball's center
    radius: float  # apparent radius in pixels, as it would look at the image center
    area: float  # pixels the blob covers
    clipped: bool  # the ball runs off the edge of the frame

    @property
    def bearing(self):
        """Radians left of the robot's nose, seen from the axle."""
        return math.atan2(self.left, self.forward)

    @property
    def range(self):
        """Meters from the axle."""
        return math.hypot(self.forward, self.left)


@dataclass(frozen=True)
class Candidate:
    """One ball-colored blob: what it measured as, or why it is not the ball."""

    ball: FrontBall | None
    reason: str
    area: float
    center: tuple[float, float]  # pixel centroid


def fit_cone(rays):
    """Fit the cone of unit rays that graze a sphere. Returns (axis, half angle, RMS misfit in radians, share of rays kept) or None.

    Every grazing ray v satisfies v . axis = cos(angle), which is linear in w = axis / cos(angle): v . w = 1. Near the image center this is the usual algebraic circle fit.
    One refit drops rays that miss by more than three times the median, such as a notch where a highlight or a shadow left the color range.
    """
    keep = np.ones(len(rays), bool)
    for _ in range(2):
        w, *_ = np.linalg.lstsq(rays[keep], np.ones(int(keep.sum())), rcond=None)
        squared = float(w @ w)
        if squared <= 1.0:
            return None  # no real cone: the rays do not lie on a circle
        axis = w / math.sqrt(squared)
        angle = math.atan(math.sqrt(squared - 1.0))
        misfit = np.abs(np.arccos(np.clip(rays @ axis, -1.0, 1.0)) - angle)
        keep = misfit <= 3 * np.median(misfit) + 1e-9
        if keep.sum() < MIN_EDGE_POINTS:
            return None
    return axis, angle, float(np.sqrt(np.mean(misfit[keep] ** 2))), float(keep.mean())


class FrontCamera:
    """Find the ball in front-camera images. Reads the `front_camera` block of the field config, and the ball's color range and radius from its `ball` block."""

    def __init__(self, config):
        front = {**DEFAULTS, **(config.get("front_camera") or {})}
        ball = config["ball"]
        self.color = ColorRange(tuple(front["lower"] or ball["lower"]), tuple(front["upper"] or ball["upper"]))
        self.radius = float(ball["radius"])
        self.matrix = None if front["matrix"] is None else np.asarray(front["matrix"], float)
        self.image_size = tuple(int(x) for x in front["image_size"])
        self.distortion = np.asarray(front["distortion"], float)
        self.fov = math.radians(float(front["horizontal_fov"]))
        self.position = np.asarray(front["position"], float)
        if self.matrix is not None and (self.matrix.shape != (3, 3) or min(self.matrix[0, 0], self.matrix[1, 1]) <= 0):
            raise ValueError("front_camera.matrix must be a 3x3 camera matrix")
        if not 0 < self.fov < math.pi or self.position.shape != (3,) or not self.radius > 0:
            raise ValueError("front_camera needs a horizontal_fov between 0 and 180 degrees, a three-number position and a positive ball radius")
        yaw, pitch = math.radians(float(front["yaw"])), math.radians(float(front["pitch"]))
        # The camera's axes (x right, y down, z out of the lens) in the robot's frame (x forward, y left, z up), for a level camera facing forward, then pitched down and turned left.
        level = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
        down = np.array([[math.cos(pitch), 0.0, math.sin(pitch)], [0.0, 1.0, 0.0], [-math.sin(pitch), 0.0, math.cos(pitch)]])
        left = np.array([[math.cos(yaw), -math.sin(yaw), 0.0], [math.sin(yaw), math.cos(yaw), 0.0], [0.0, 0.0, 1.0]])
        self.rotation = left @ down @ level

    def intrinsics(self, width, height):
        """The camera matrix for an image of this size: the calibrated one scaled to it, or one worked out from the horizontal field of view."""
        if self.matrix is None:
            f = (width / 2) / math.tan(self.fov / 2)
            return np.array([[f, 0.0, (width - 1) / 2], [0.0, f, (height - 1) / 2], [0.0, 0.0, 1.0]])
        return np.diag([width / self.image_size[0], height / self.image_size[1], 1.0]) @ self.matrix

    def detect(self, image):
        """The ball in a BGR image, or None if no blob passes or two far-apart blobs do."""
        found = [c.ball for c in self.examine(image) if c.ball is not None]
        if not found:
            return None
        best = max(found, key=lambda b: b.area)
        if any(math.hypot(b.forward - best.forward, b.left - best.left) > SAME_BALL for b in found):
            return None  # two balls, or the ball and something its color: trust neither
        return best

    def examine(self, image):
        """Every ball-colored blob in a BGR image, biggest first, with what it measured as or why it was rejected. scripts/front_check.py prints these."""
        height, width = image.shape[:2]
        k = self.intrinsics(width, height)
        contours, _ = cv2.findContours(color_mask(image, self.color), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        out = []
        for contour in contours:
            area = cv2.contourArea(contour)
            m = cv2.moments(contour)
            if area < 2 or m["m00"] <= 0:
                continue
            center = (m["m10"] / m["m00"], m["m01"] / m["m00"])
            ball, reason = self._measure(contour.reshape(-1, 2).astype(float), area, center, k, width, height)
            out.append(Candidate(ball, reason, area, center))
        return sorted(out, key=lambda c: c.area, reverse=True)

    def _rays(self, pixels, k):
        """Unit rays in the camera's frame through these pixels, undistorted."""
        if np.any(self.distortion):
            normalized = cv2.undistortPoints(pixels.reshape(-1, 1, 2), k, self.distortion).reshape(-1, 2)
        else:
            normalized = (pixels - (k[0, 2], k[1, 2])) / (k[0, 0], k[1, 1])
        rays = np.column_stack([normalized, np.ones(len(normalized))])
        return rays / np.linalg.norm(rays, axis=1, keepdims=True)

    def _measure(self, points, area, center, k, width, height):
        on_border = (points[:, 0] <= 0) | (points[:, 0] >= width - 1) | (points[:, 1] <= 0) | (points[:, 1] >= height - 1)
        clipped = bool(on_border.any())
        edge = points[~on_border]
        rays = self._rays(edge, k) if len(edge) >= MIN_EDGE_POINTS else None
        fit = None if rays is None else fit_cone(rays)
        if fit is None:
            if area >= FILLED * width * height:
                return self._against_lens(center, area, k, width, height), ""
            return None, "too little outline in view to fit" if len(edge) < MIN_EDGE_POINTS else "outline is not a circle"
        axis, angle, misfit, kept = fit
        angle += EDGE_BIAS / k[0, 0]
        radius = k[0, 0] * math.tan(angle)
        if radius < MIN_RADIUS:
            return None, f"too small ({radius:.1f} px radius)"
        if misfit > ROUNDNESS * angle or kept < KEEP:
            return None, f"not round (misfit {misfit / angle:.0%} of its radius, {kept:.0%} of the outline fits)"
        across = np.cross(axis, [0.0, 1.0, 0.0] if abs(axis[1]) < 0.9 else [1.0, 0.0, 0.0])
        across /= np.linalg.norm(across)
        around = np.arctan2(rays @ np.cross(axis, across), rays @ across)
        arc = len(np.unique(np.floor((around + math.pi) / (math.pi / 6)).astype(int) % 12))
        if arc < MIN_ARC:
            return None, f"only {arc}/12 of the outline in view"
        distance = self.radius / math.sin(angle)
        if distance > MAX_RANGE:
            return None, f"farther than {MAX_RANGE} m ({distance:.2f} m)"
        ball = self._place(axis, distance, radius, area, clipped)
        return (ball, "") if ball is not None else (None, "not on the floor")

    def _place(self, axis, distance, radius, area, clipped):
        """The ball in the robot's frame, or None if its center is not where a ball on the floor would be."""
        center = self.position + distance * (self.rotation @ axis)
        if abs(center[2] - self.radius) > HEIGHT_TOLERANCE[0] + HEIGHT_TOLERANCE[1] * distance:
            return None
        return FrontBall(float(center[0]), float(center[1]), float(distance), float(radius), float(area), clipped)

    def _against_lens(self, center, area, k, width, height):
        """A blob that fills the frame with no outline to fit is the ball against the lens: it is at most as far as a ball that just fills the narrower field of view."""
        half = min(math.atan(width / 2 / k[0, 0]), math.atan(height / 2 / k[1, 1]))
        distance = self.radius / math.sin(half)
        forward, left, _ = self.position + distance * (self.rotation @ self._rays(np.array([center]), k)[0])
        return FrontBall(float(forward), float(left), float(distance), max(width, height) / 2, float(area), True)
