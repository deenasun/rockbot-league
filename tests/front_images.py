"""Draw what the front camera would see of a ball, for tests that have no simulator."""

import math

import numpy as np

GREEN_FLOOR = (90, 110, 90)  # BGR


def render(camera, size, forward, left, height, radius, color, image=None):
    """Draw a ball centered at (forward, left, height) from the axle middle the way `camera` (a FrontCamera) would see it: every pixel whose ray passes through the ball gets `color`."""
    width, rows = size
    k = camera.intrinsics(width, rows)
    u, v = np.meshgrid(np.arange(width), np.arange(rows))
    rays = np.stack([(u - k[0, 2]) / k[0, 0], (v - k[1, 2]) / k[1, 1], np.ones(u.shape)], -1)
    rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
    center = camera.rotation.T @ (np.array([forward, left, height]) - camera.position)
    distance = np.linalg.norm(center)
    inside = rays @ (center / distance) > math.cos(math.asin(min(1.0, radius / distance)))
    if image is None:
        image = np.full((rows, width, 3), GREEN_FLOOR, np.uint8)
    image[inside] = color
    return image
