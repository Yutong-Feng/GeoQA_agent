from pathlib import Path

import pytest

from geoqa.config import Settings, load_settings

REPO = Path(__file__).resolve().parents[1]
COUNTS = ("max_rounds", "max_turns_per_round", "preview_rows", "interpreter_max_turns", "interpreter_max_attempts",
          "interpreter_max_depth", "interpreter_preview_rows")


def test_repo_settings_load():
    assert load_settings(REPO / "configs" / "settings.toml") == Settings(
        max_rounds=3, max_turns_per_round=20, preview_rows=20, runs_dir=Path("runs"),
        interpreter_max_turns=12, interpreter_max_attempts=3, interpreter_max_depth=3, interpreter_preview_rows=40,
    )


@pytest.mark.parametrize("key", COUNTS)
@pytest.mark.parametrize("value", ["0", "-1", "1.5", "true"])
def test_invalid_counts_rejected(key, value, tmp_path):
    path = tmp_path / "settings.toml"
    path.write_text("".join(f"{k} = {value if k == key else 3}\n" for k in COUNTS) + 'runs_dir = "runs"\n')
    with pytest.raises(ValueError, match=key):
        load_settings(path)
