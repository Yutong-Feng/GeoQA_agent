"""One real Answering round per profile in `configs/llm.toml`, over the fixture data.

These tests call vendor APIs, cost money and need `secrets/api_keys.toml`, so they are
deselected by default. Run them with `pytest -m live tests/answering`, optionally narrowed
with `-k <profile>`. A profile whose key is missing is skipped.
"""

from pathlib import Path

import pytest

from geoqa.answering.agent import AnsweringAgent
from geoqa.config import load_settings
from geoqa.contracts.task import Delivered
from geoqa.llm.config import SessionFactory, load_key
from geoqa.pipeline import answer_question
from tests.answering.scripted import LLM_CONFIG, REPO, FakeExperimentAgent
from tests.fakes import FakeDataAgent
from tests.fakes_scripted import ScriptedValidator

KEYS = Path("secrets/api_keys.toml")
SETTINGS = load_settings(REPO / "configs" / "settings.toml")


@pytest.mark.live
@pytest.mark.parametrize("profile", sorted(LLM_CONFIG.profiles))
def test_round_delivers_a_cited_answer(profile, tmp_path):
    try:
        load_key(KEYS, LLM_CONFIG.profiles[profile].key)
    except (FileNotFoundError, KeyError) as e:
        pytest.skip(str(e))
    sessions = SessionFactory(LLM_CONFIG, KEYS).with_roles({"answering": profile})
    data = FakeDataAgent.from_fixtures()
    agent = AnsweringAgent(data, FakeExperimentAgent(data), sessions,
                           max_turns=SETTINGS.max_turns_per_round, preview_rows=SETTINGS.preview_rows)

    outcome = answer_question("Which district had the highest mean traffic volume in early 2024?", agent,
                              ScriptedValidator([True]), max_rounds=1, runs_dir=tmp_path)

    assert isinstance(outcome, Delivered), outcome.reason
    assert outcome.context.steps and outcome.answer.claims
    assert all(c.evidence for c in outcome.answer.claims)
    assert "D03" in outcome.answer.text
    (run,) = outcome.context.model_runs
    assert run.profile == profile and run.input_tokens > 0 and run.output_tokens > 0
