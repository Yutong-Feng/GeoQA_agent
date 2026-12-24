"""The model-backed interpreter on one real model per profile in `configs/llm.toml`.

These tests call vendor APIs, cost money and need `secrets/api_keys.toml`, so they are
deselected by default. Run them with `pytest -m live tests/validation`, optionally narrowed
with `-k <profile>`. A profile whose key is missing is skipped.
"""

from pathlib import Path

import pytest

from geoqa.config import load_settings
from geoqa.llm.config import SessionFactory, load_key
from geoqa.validation.agent import Validator
from geoqa.validation.interpreter import ModelInterpreter
from geoqa.validation.scoring import record
from tests.answering.scripted import LLM_CONFIG, REPO
from tests.validation.national import COUNTRIES, DATA, GDPPC, PPP, QUESTION, gain_cagr, request, steps

KEYS = Path("secrets/api_keys.toml")
SETTINGS = load_settings(REPO / "configs" / "settings.toml")


def _interpreter(profile: str) -> ModelInterpreter:
    try:
        load_key(KEYS, LLM_CONFIG.profiles[profile].key)
    except (FileNotFoundError, KeyError) as e:
        pytest.skip(str(e))
    sessions = SessionFactory(LLM_CONFIG, KEYS).with_roles({"interpreter": profile})
    return ModelInterpreter(DATA, sessions, max_turns=SETTINGS.interpreter_max_turns,
                            max_attempts=SETTINGS.interpreter_max_attempts, max_depth=SETTINGS.interpreter_max_depth,
                            preview_rows=SETTINGS.interpreter_preview_rows)


@pytest.mark.live
@pytest.mark.parametrize("profile", sorted(LLM_CONFIG.profiles))
def test_the_teaser_case_end_to_end(profile):
    interpreter = _interpreter(profile)
    reading = interpreter.read_question(QUESTION)
    sources = {f"{s.dataset}.{s.field}" for m in reading.measures for s in m.sources}
    assert "wb_gdppc.NY.GDP.PCAP.CD" in sources and "owid_gdppc.GDP per capita" not in sources

    decisions = {}
    for dataset, gdppc in (("wb_gdppc", GDPPC), ("owid_gdppc", PPP)):
        leader = max(COUNTRIES, key=lambda c: gain_cagr(c, gdppc))
        report = Validator(DATA, interpreter.for_question(reading)).review(
            request(steps(dataset), leader, round(gain_cagr(leader, gdppc) / 1e12, 2)))
        decisions[dataset] = record(report)
    assert decisions["wb_gdppc"]["decision"] == "pass", decisions["wb_gdppc"]
    assert decisions["owid_gdppc"]["decision"] == "refute"
    assert "information" in decisions["owid_gdppc"]["root_levels"]
