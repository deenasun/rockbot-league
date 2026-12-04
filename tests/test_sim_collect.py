import json

from rockbot_core.sim import collect


def test_collect_records_logs_and_skips_episodes_on_a_rerun(tmp_path, capsys):
    arguments = [
        "--collection",
        "test",
        "--scenes",
        "kickoff",
        "--episodes",
        "2",
        "--no-video",
        "--root",
        str(tmp_path / "raw"),
        "--runs",
        str(tmp_path / "runs"),
    ]
    collect.main(arguments)
    for seed in (0, 1):
        meta = json.loads(
            (
                tmp_path / "raw" / "test" / "kickoff" / f"episode_{seed:04d}" / "meta.json"
            ).read_text()
        )
        assert meta["scene"] == "kickoff" and meta["seed"] == seed and meta["cameras"] == []
    lines = (tmp_path / "raw" / "test" / "episodes.jsonl").read_text().splitlines()
    assert sorted(json.loads(line)["seed"] for line in lines) == [0, 1]
    metrics = (tmp_path / "runs" / "collect-test" / "metrics.jsonl").read_text()
    rows = [json.loads(line) for line in metrics.splitlines()]
    episodes = [row for row in rows if "scene" in row]
    assert sorted(row["seed"] for row in episodes) == [0, 1]
    assert all(key in episodes[0] for key in ("success", "score_time", "duration", "side"))
    assert "success_rate/kickoff" in rows[-1]
    collect.main(arguments)
    assert "0 episodes to record, 2 already there" in capsys.readouterr().out
