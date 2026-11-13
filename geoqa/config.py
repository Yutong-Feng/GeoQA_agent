"""Runtime settings loaded from a TOML file."""

import tomllib
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    """Settings for `geoqa.pipeline.answer_question` and the Answering Agent.

    Attributes:
        max_rounds: Draft and review rounds before a task escalates to human review.
        max_turns_per_round: Model calls the Answering Agent may make in one round before
            the task escalates.
        preview_rows: Rows of a query result the Answering Agent shows its model.
        runs_dir: Directory holding one JSON file per task context.
    """

    max_rounds: int
    max_turns_per_round: int
    preview_rows: int
    runs_dir: Path

    def __post_init__(self) -> None:
        for name in ("max_rounds", "max_turns_per_round", "preview_rows"):
            value = getattr(self, name)
            # bool is an int subclass, and `true` in TOML is never a count.
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{name} must be an integer of at least 1, got {value!r}")


def load_settings(path: Path) -> Settings:
    """Reads settings from a TOML file with one key per `Settings` attribute.

    `runs_dir` is kept as written, so a relative path resolves against the working
    directory of the process, not against the TOML file.
    """
    with open(path, "rb") as f:
        raw = tomllib.load(f)
    return Settings(
        max_rounds=raw["max_rounds"],
        max_turns_per_round=raw["max_turns_per_round"],
        preview_rows=raw["preview_rows"],
        runs_dir=Path(raw["runs_dir"]),
    )
