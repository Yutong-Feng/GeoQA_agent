"""Persist task contexts as JSON, one file per task."""

import os
import tempfile
from pathlib import Path

from geoqa.contracts.task import TaskContext


def save_context(ctx: TaskContext, runs_dir: Path) -> Path:
    """Writes `ctx` to `runs_dir/<task_id>.json`, replacing any earlier version atomically.

    The JSON goes to a temp file in the same directory first and is then renamed over the
    target, so a crash mid-write never leaves a truncated file behind.

    Returns:
        Path of the written file.
    """
    runs_dir = Path(runs_dir)
    runs_dir.mkdir(parents=True, exist_ok=True)
    path = runs_dir / f"{ctx.task_id}.json"
    fd, tmp = tempfile.mkstemp(dir=runs_dir, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(ctx.model_dump_json(indent=2))
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return path


def load_context(path: Path) -> TaskContext:
    """Reads a context written by `save_context`, validating it on the way in."""
    return TaskContext.model_validate_json(Path(path).read_text(encoding="utf-8"))
