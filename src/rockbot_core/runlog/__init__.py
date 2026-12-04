"""A small, file-based run tracker in the spirit of wandb. See rockbot_core/runlog/run.py for the folder layout."""

from rockbot_core.runlog.run import Run, init, read_json, read_jsonl

__all__ = ["Run", "init", "read_json", "read_jsonl"]
