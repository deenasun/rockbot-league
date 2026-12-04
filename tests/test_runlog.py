import sys
import types
from html.parser import HTMLParser
from pathlib import Path

import imageio_ffmpeg
import numpy as np
import pytest
import torch

from rockbot_core import runlog
from rockbot_core.runlog.dashboard import chart_specs, load_run, nice_ticks, write_dashboard


def frames(count=12, width=65, height=49):
    return [np.full((height, width, 3), 10 * index, dtype=np.uint8) for index in range(count)]


def test_log_writes_metrics_summary_and_config(tmp_path):
    run = runlog.init(
        project="rockbot",
        name="flow-test",
        config={"lr": 3e-4, "dataset": Path("data/v1.zarr"), "hidden_dims": (64, 64)},
        root=tmp_path,
    )
    run.log({"train/loss": 0.5, "val/loss": np.float32(0.6)}, step=100)
    run.log(
        {"train/loss": 0.25, "eval/overall/success_rate": np.float64("nan"), "done": True}, step=200
    )

    rows = runlog.read_jsonl(tmp_path / "flow-test" / "metrics.jsonl")
    assert [row["step"] for row in rows] == [100, 200]
    assert rows[0]["val/loss"] == pytest.approx(0.6)
    assert rows[1]["eval/overall/success_rate"] is None
    assert rows[1]["done"] == 1
    assert all(row["wall_time"] >= 0 for row in rows)

    config = runlog.read_json(tmp_path / "flow-test" / "config.json")
    assert config == {"lr": 3e-4, "dataset": "data/v1.zarr", "hidden_dims": [64, 64]}

    summary = runlog.read_json(tmp_path / "flow-test" / "summary.json")
    assert summary["status"] == "running"
    assert summary["last_step"] == 200
    assert summary["train/loss"] == 0.25
    assert summary["val/loss"] == pytest.approx(0.6)

    run.summary["final/flow_10/overall/success_rate"] = 0.8
    run.finish()
    summary = runlog.read_json(tmp_path / "flow-test" / "summary.json")
    assert summary["status"] == "finished"
    assert summary["final/flow_10/overall/success_rate"] == 0.8
    assert (tmp_path / "flow-test" / "index.html").exists()


def test_step_defaults_to_the_next_step(tmp_path):
    run = runlog.init(name="steps", root=tmp_path)
    run.log({"collect/success": 1})
    run.log({"collect/success": 0})
    assert [row["step"] for row in runlog.read_jsonl(run.path / "metrics.jsonl")] == [0, 1]


def test_non_numbers_and_row_fields_are_refused(tmp_path):
    run = runlog.init(name="bad", root=tmp_path)
    with pytest.raises(TypeError):
        run.log({"eval/frames": np.zeros((2, 2))}, step=1)
    with pytest.raises(ValueError, match="episode/wall_time"):
        run.log({"wall_time": 3.2}, step=1)
    run.log({"scene": "kickoff", "side": None, "score_time": None}, step=1)
    assert runlog.read_jsonl(run.path / "metrics.jsonl")[0]["scene"] == "kickoff"


def test_video_from_frames_is_h264_with_every_frame(tmp_path):
    run = runlog.init(name="video", root=tmp_path)
    path = run.log_video(
        "eval/rollout/wrong_side_1000", frames(), step=2000, fps=20, caption="scored in 9.1 s"
    )
    assert path == run.path / "media" / "eval" / "rollout" / "wrong_side_1000" / "step_002000.mp4"
    frame_count, _ = imageio_ffmpeg.count_frames_and_secs(str(path))
    assert frame_count == 12
    meta = next(imageio_ffmpeg.read_frames(str(path)))
    assert meta["codec"] == "h264"
    assert meta["size"] == (66, 50)

    media = runlog.read_jsonl(run.path / "media.jsonl")
    assert media == [
        {
            "step": 2000,
            "key": "eval/rollout/wrong_side_1000",
            "type": "video",
            "path": "media/eval/rollout/wrong_side_1000/step_002000.mp4",
            "caption": "scored in 9.1 s",
        }
    ]


def test_video_and_image_from_existing_files(tmp_path):
    run = runlog.init(name="copies", root=tmp_path)
    first = run.log_video("eval/clip", frames(), step=10)
    copied = run.log_video("eval/clip", first, step=20)
    assert copied.read_bytes() == first.read_bytes()

    image = run.log_image("eval/samples", np.random.default_rng(0).random((30, 40, 3)), step=10)
    again = run.log_image("eval/samples", image, step=10)
    assert again.name == "step_000010_1.png"
    types_logged = [row["type"] for row in runlog.read_jsonl(run.path / "media.jsonl")]
    assert types_logged == ["video", "video", "image", "image"]


def test_checkpoint_round_trip(tmp_path):
    run = runlog.init(name="checkpoint", root=tmp_path)
    path = run.save_checkpoint({"model": {"weight": torch.ones(3)}, "step": 2000}, step=2000)
    assert path.name == "step_002000.pt"
    loaded = torch.load(path, weights_only=True)
    assert loaded["step"] == 2000 and torch.equal(loaded["model"]["weight"], torch.ones(3))


def test_taken_name_raises_unless_resumed(tmp_path):
    run = runlog.init(name="collect-v1", config={"episodes": 10}, root=tmp_path)
    run.log({"collect/success": 1}, step=0)
    with pytest.raises(FileExistsError):
        runlog.init(name="collect-v1", root=tmp_path)
    resumed = runlog.init(name="collect-v1", config={"episodes": 20}, root=tmp_path, resume=True)
    resumed.log({"collect/success": 0})
    rows = runlog.read_jsonl(tmp_path / "collect-v1" / "metrics.jsonl")
    assert [row["step"] for row in rows] == [0, 1]
    assert runlog.read_json(tmp_path / "collect-v1" / "config.json") == {"episodes": 20}


def test_wandb_mirror_needs_the_package_and_mirrors_every_call(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "wandb", None)
    with pytest.raises(ImportError, match="uv add wandb"):
        runlog.init(name="no-wandb", root=tmp_path, wandb=True)

    calls = []
    fake = types.SimpleNamespace(
        init=lambda **kwargs: calls.append(("init", kwargs["name"])),
        log=lambda data, step: calls.append(("log", sorted(data), step)),
        Video=lambda path, fps, caption: ("video", path),
        Image=lambda path, caption: ("image", path),
        summary={},
        finish=lambda: calls.append(("finish",)),
    )
    monkeypatch.setitem(sys.modules, "wandb", fake)
    run = runlog.init(name="mirrored", root=tmp_path, wandb=True)
    run.log({"train/loss": 1.0}, step=1)
    run.log_video("eval/clip", frames(), step=2)
    run.finish(dashboard=False)
    assert calls == [
        ("init", "mirrored"),
        ("log", ["train/loss"], 1),
        ("log", ["eval/clip"], 2),
        ("finish",),
    ]


class PageCounter(HTMLParser):
    def __init__(self):
        super().__init__()
        self.tags = {}
        self.sources = []

    def handle_starttag(self, tag, attributes):
        self.tags[tag] = self.tags.get(tag, 0) + 1
        attributes = dict(attributes)
        if tag in ("video", "img") and "src" in attributes:
            self.sources.append(attributes["src"])


def make_run(root, name, policy_type, loss_scale):
    run = runlog.init(name=name, config={"policy_type": policy_type, "lr": 3e-4}, root=root)
    for step in range(100, 1001, 100):
        run.log({"train/loss": loss_scale / step, "train/lr": 3e-4}, step=step)
    for step in (500, 1000):
        run.log(
            {
                "val/loss": loss_scale / step,
                "eval/kickoff/success_rate": step / 1000,
                "eval/wrong_side/success_rate": step / 2000,
            },
            step=step,
        )
        run.log_video("rollout/wrong_side_1000", frames(), step=step, caption="scored")
        run.log_image("eval/samples", np.zeros((20, 30, 3), dtype=np.uint8), step=step)
    run.finish(dashboard=False)
    return run.path


def test_dashboard_for_one_run(tmp_path):
    path = make_run(tmp_path, "flow-v1", "flow", 50.0)
    out = write_dashboard([path])
    assert out == path / "index.html"
    page = PageCounter()
    page.feed(out.read_text())
    # Chart groups: loss (train/loss, val/loss), lr, and success_rate (kickoff, wrong_side).
    assert len(chart_specs([load_run(path)])) == 3
    assert page.tags["figure"] == 3
    # One row per step (500, 1000) and one column per media key (the video and the samples image).
    assert page.tags["video"] == 2 and page.tags["img"] == 2
    assert all((out.parent / source.split("#")[0]).exists() for source in page.sources)
    assert "https://" not in out.read_text() and "http://" not in out.read_text()


def test_dashboard_overlays_several_runs(tmp_path):
    flow = make_run(tmp_path, "flow-v1", "flow", 50.0)
    mse = make_run(tmp_path, "mse-v1", "mse", 80.0)
    out = write_dashboard([flow, mse])
    assert out == tmp_path.resolve() / "index.html"
    specs = chart_specs([load_run(flow), load_run(mse)])
    # One chart per key, each showing both runs.
    assert [title for _, title, _ in specs] == [
        "train/loss",
        "val/loss",
        "train/lr",
        "eval/kickoff/success_rate",
        "eval/wrong_side/success_rate",
    ]
    assert all([label for label, _, _ in lines] == ["flow-v1", "mse-v1"] for _, _, lines in specs)
    page = PageCounter()
    page.feed(out.read_text())
    assert page.tags["video"] == 4
    assert all((out.parent / source.split("#")[0]).exists() for source in page.sources)
    assert "class=differs" in out.read_text()


def test_nice_ticks_cover_the_range():
    assert nice_ticks(0, 1) == [0, 0.2, 0.4, 0.6, 0.8, 1.0]
    ticks = nice_ticks(0.013, 0.87)
    assert ticks[0] <= 0.013 and ticks[-1] >= 0.87 and len(ticks) <= 7
