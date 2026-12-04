"""Collect training data without a window. A planner, the scripted expert by default, plays every scene and seed. Each episode gets its own raw folder, and its metrics are logged to the run runs/collect-<collection>.

    uv run python -m rockbot_core.sim.collect --collection v1 --scenes all --episodes 40 --planner scripted \
        --cameras overhead,onboard,chase,broadcast --size 320x240 --workers 4

Episodes that already have a meta.json are skipped, so you can rerun an interrupted collection and it continues where it stopped.
"""

import argparse
import json
import multiprocessing
import time
from pathlib import Path

from rockbot_core.runner import run_episode
from rockbot_core.sim.recorder import RAW_ROOT, REPOSITORY, Recorder
from rockbot_core.sim.scenes import list_scenes
from rockbot_core.sim.world import World

WORLD = None


def parse_arguments(argv=None):
    parser = argparse.ArgumentParser(description="Record planner episodes in the simulator.")
    parser.add_argument("--collection", required=True, help="name of the folder under data/raw")
    parser.add_argument("--scenes", default="all", help="comma-separated scene names, or all")
    parser.add_argument("--episodes", type=int, default=40, help="episodes per scene")
    parser.add_argument("--start-seed", type=int, default=0)
    parser.add_argument(
        "--planner", default="scripted", help="scripted, or a flow checkpoint or run folder"
    )
    parser.add_argument("--cameras", default="overhead,onboard,chase,broadcast")
    parser.add_argument("--size", default="320x240", help="video size, WIDTHxHEIGHT")
    parser.add_argument("--no-video", action="store_true", help="write states only")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--root", default=str(RAW_ROOT))
    parser.add_argument(
        "--observation-noise", action="store_true", help="plan from world.observe(), not the truth"
    )
    parser.add_argument(
        "--overwrite", action="store_true", help="redo episodes that already have a meta.json"
    )
    parser.add_argument(
        "--no-log", action="store_true", help="skip the runs/collect-<collection> log"
    )
    parser.add_argument("--runs", default=str(REPOSITORY / "runs"), help="folder of the run logs")
    return parser.parse_args(argv)


def make_planner(name):
    if name == "scripted":
        from rockbot_core.planners.scripted import ScriptedPlanner

        return ScriptedPlanner()
    from rockbot_core.planners.flow import FlowPlanner

    return FlowPlanner(name)


def record_episode(job):
    """Run one episode, write its folder and return its metrics. Each worker process builds one World and resets it for every episode."""
    global WORLD
    scene, seed, options = job
    if WORLD is None:
        WORLD = World(scene, seed, cameras=options["cameras"], render_size=options["size"])
    WORLD.reset(scene, seed)
    planner = make_planner(options["planner"])
    recorder = Recorder(
        WORLD,
        options["collection"],
        planner=planner.name,
        root=options["root"],
        video=options["video"],
    )
    start = time.perf_counter()
    result = run_episode(
        WORLD, planner, on_step=recorder.on_step, observation_noise=options["observation_noise"]
    )
    folder = recorder.finish(result)
    return {
        "scene": scene,
        "seed": seed,
        "success": result["success"],
        "score_time": result["score_time"],
        "duration": result["duration"],
        "side": result["side"],
        "path_length": result["path_length"],
        "fallbacks": result["fallbacks"],
        "fallback_fraction": result["fallback_fraction"],
        "last_rejection": result["last_rejection"],
        "real_time_factor": result["duration"] / (time.perf_counter() - start),
        "folder": str(folder),
    }


def main(argv=None):
    arguments = parse_arguments(argv)
    scenes = list_scenes() if arguments.scenes == "all" else arguments.scenes.split(",")
    width, height = (int(value) for value in arguments.size.split("x"))
    root = Path(arguments.root)
    options = {
        "collection": arguments.collection,
        "planner": arguments.planner,
        "cameras": [] if arguments.no_video else arguments.cameras.split(","),
        "size": (width, height),
        "video": not arguments.no_video,
        "root": str(root),
        "observation_noise": arguments.observation_noise,
    }
    jobs, skipped = [], 0
    for scene in scenes:
        for seed in range(arguments.start_seed, arguments.start_seed + arguments.episodes):
            folder = root / arguments.collection / scene / f"episode_{seed:04d}"
            if (folder / "meta.json").exists() and not arguments.overwrite:
                skipped += 1
            else:
                jobs.append((scene, seed, options))
    print(
        f"collect {arguments.collection}: {len(jobs)} episodes to record, {skipped} already there"
    )

    run = None
    if not arguments.no_log:
        from rockbot_core import runlog

        run = runlog.init(
            project="rockbot",
            name=f"collect-{arguments.collection}",
            config=vars(arguments),
            root=arguments.runs,
            resume=True,
        )
    if arguments.workers > 1:
        pool = multiprocessing.get_context("spawn").Pool(arguments.workers)
        results = pool.imap_unordered(record_episode, jobs)
    else:
        pool = None
        results = map(record_episode, jobs)

    totals = {}
    log_path = root / arguments.collection / "episodes.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    for index, metrics in enumerate(results):
        outcome = f"goal at {metrics['score_time']:.1f} s" if metrics["success"] else "no goal"
        print(
            f"[{index + 1}/{len(jobs)}] {metrics['scene']} seed {metrics['seed']}: {outcome}, "
            f"side {metrics['side']}, {metrics['real_time_factor']:.1f}x real time"
        )
        with log_path.open("a") as file:
            file.write(json.dumps(metrics) + "\n")
        if run is not None:
            run.log(
                {
                    key: metrics[key]
                    for key in (
                        "scene",
                        "seed",
                        "success",
                        "score_time",
                        "duration",
                        "side",
                        "path_length",
                        "fallbacks",
                        "real_time_factor",
                    )
                }
            )
        wins, count = totals.get(metrics["scene"], (0, 0))
        totals[metrics["scene"]] = (wins + int(metrics["success"]), count + 1)
    if pool is not None:
        pool.close()
        pool.join()

    for scene, (wins, count) in totals.items():
        print(f"{scene}: {wins}/{count} scored")
    if run is not None:
        if totals:
            run.log(
                {f"success_rate/{scene}": wins / count for scene, (wins, count) in totals.items()}
            )
        run.finish()


if __name__ == "__main__":
    main()
