import json
import subprocess
import sys

from rockbot_core.dataset import read_episode


def run_cli(*args):
    return subprocess.run(
        [sys.executable, "-m", "rockbot_core.cli", *map(str, args)],
        text=True,
        capture_output=True,
        check=True,
    )


def test_demo_and_replay_work_without_ros(tmp_path):
    out = tmp_path / "demo"
    run_cli("demo", "--output", out, "--seconds", "3")
    episode = read_episode(out / "episode.jsonl")
    assert len(episode["states"]) >= 20
    assert episode["metadata"]["synthetic"] is True
    assert (out / "trajectory.svg").exists()
    result = json.loads(run_cli("replay", out / "episode.jsonl").stdout)
    assert result["valid_plans"] > 0


def test_saved_starts_are_reproducible_and_distinct(tmp_path):
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    run_cli("starts", "--output", a)
    run_cli("starts", "--output", b)
    assert a.read_text() == b.read_text()
    starts = json.loads(a.read_text())["starts"]
    assert len(starts) == len({s["id"] for s in starts}) == 20


def test_toy_demo_completes_forward_goal_crossing(tmp_path):
    result = json.loads(run_cli("demo", "--output", tmp_path / "score", "--seconds", "20").stdout)
    assert result["scored_in_toy_model"] is True
