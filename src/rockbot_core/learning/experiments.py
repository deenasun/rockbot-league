"""Compare a policy as-is, after fine-tuning, and trained from scratch, all on the same scenes and seeds."""

import argparse
import json
from pathlib import Path

from .evaluation import final_comparison, held_out_check, make_world, scene_list


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("pretrained", "finetuned", "scratch"):
        p.add_argument("--" + name, type=Path)
    p.add_argument("--dataset", type=Path)
    p.add_argument("--steps", type=int, default=10)
    p.add_argument("--episodes", type=int, default=5)
    p.add_argument("--seed", type=int, default=1000)
    p.add_argument("--scenes", nargs="*", default=[])
    p.add_argument("--output", type=Path, default=Path("runs/experiments.json"))
    args = p.parse_args()
    entries = [
        (name, getattr(args, name), args.steps)
        for name in ("pretrained", "finetuned", "scratch")
        if getattr(args, name) is not None
    ]
    if not entries or args.steps < 1 or args.episodes < 0:
        p.error("provide at least one checkpoint, positive steps and nonnegative episodes")
    summary = held_out_check(entries, args.dataset) if args.dataset else {}
    if args.episodes:
        world = make_world(cameras=())
        try:
            summary.update(
                final_comparison(world, entries, scene_list(args.scenes), args.episodes, args.seed)
            )
        finally:
            world.close()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(
            {
                "checkpoints": {name: str(path) for name, path, _ in entries},
                "seed": args.seed,
                "metrics": summary,
            },
            indent=2,
        )
        + "\n"
    )
    print(args.output)


if __name__ == "__main__":
    main()
