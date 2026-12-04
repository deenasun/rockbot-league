"""Detect when the ball crosses the goal line, and summarize results from the saved starting positions without leaving out failed or missing runs."""

import math

import numpy as np


def goal_crossed(previous, current, goal, ball_radius=0.05):
    a, b = sorted(np.asarray(goal, float), key=lambda p: p[1])
    tangent = b - a
    width = np.linalg.norm(tangent)
    if width <= 2 * ball_radius:
        return False
    tangent /= width
    normal = np.array([tangent[1], -tangent[0]])
    old, new = np.asarray(previous) - a, np.asarray(current) - a
    d0, d1 = np.dot(old, normal), np.dot(new, normal)
    if not d0 < ball_radius <= d1:
        return False
    crossing = old + (new - old) * (ball_radius - d0) / (d1 - d0)
    along = np.dot(crossing, tangent)
    return bool(ball_radius <= along <= width - ball_radius)


def saved_starts(seed=106, count=20, width=2.0, height=1.5):
    if min(width, height) < 1.2:
        raise ValueError("default start sampler needs a field at least 1.2 m wide and high")
    rng = np.random.default_rng(seed)
    starts = []
    while len(starts) < count:
        robot = [
            float(rng.uniform(-width / 2 + 0.2, width / 2 - 0.4)),
            float(rng.uniform(-height / 2 + 0.2, height / 2 - 0.2)),
            float(rng.uniform(-math.pi, math.pi)),
        ]
        ball = [
            float(rng.uniform(-width / 2 + 0.5, width / 2 - 0.5)),
            float(rng.uniform(-height / 2 + 0.4, height / 2 - 0.4)),
        ]
        if np.linalg.norm(np.array(robot[:2]) - ball) < 0.35:
            continue
        starts.append({"id": f"{len(starts) + 1:02d}", "robot": robot, "ball": ball})
    return {
        "seed": seed,
        "field_width": width,
        "field_height": height,
        "goal": [[width / 2, -0.2], [width / 2, 0.2]],
        "starts": starts,
    }


def summarize_results(results, expected_start_ids=None):
    expected = set(
        expected_start_ids if expected_start_ids is not None else (f"{i:02d}" for i in range(1, 21))
    )
    ids = [r["start_id"] for r in results]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate start IDs; summarize one preselected trial per saved start")
    if set(ids) - expected:
        raise ValueError("trial IDs do not belong to the saved-start manifest")
    successes = 0
    for row in results:
        elapsed = row["elapsed_s"]
        if not isinstance(row["success"], bool) or not math.isfinite(elapsed) or elapsed < 0:
            raise ValueError("invalid trial result")
        successes += row["success"] and elapsed <= 60
    return {
        "completed": len(results),
        "successes": successes,
        "success_rate": successes / len(results) if results else 0.0,
        "target_met": len(expected) == 20 and set(ids) == expected and successes >= 14,
    }
