# GeoQA Agent

A multi-agent system that answers urban policy questions from a data lake. An Answering Agent drafts answers backed by data queries and statistical experiments, a Validate Agent reviews them, and only answers that pass review reach the user. This repository holds the contracts shared by all agents, the online quality gate, the Answering, Experiment and Validate Agents and the test stand-ins. See [docs/architecture.md](docs/architecture.md) for the agent roles and call relations, [docs/framework.md](docs/framework.md) for the framework design, [docs/answering.md](docs/answering.md), [docs/experiment.md](docs/experiment.md) and [docs/validation.md](docs/validation.md) for the three agents in this repository, [docs/interpreter.md](docs/interpreter.md) for the model-backed interpreter, [docs/llm.md](docs/llm.md) for model access and LLM profiles, and [docs/experiments.md](docs/experiments.md) for the validator experiments.

## Install

Requires Python 3.13.

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
mkdir -p secrets && cp configs/api_keys.example.toml secrets/api_keys.toml
```

Fill in the keys in `secrets/api_keys.toml`. The `secrets/` folder is gitignored.

## Run

```bash
.venv/bin/python -m pytest
```

## Layout

```
geoqa/
  contracts/        message types and agent interfaces shared by all teams
  pipeline.py       online quality gate
  store.py          saving and loading task contexts
  config.py         settings loader
  answering/        Answering Agent, result previews and versioned prompts
  experiment/       Experiment Agent and its registry of statistical methods
  validation/       Validate Agent, which checks claims on evidence it replays, and its model-backed interpreter
  llm/              chat sessions on Claude, OpenAI and OpenAI-compatible vendors
  data_agent/       Singapore Data Agent over local files, with an HTTP adapter
experiments/        validator experiments on the geoanswer benchmark, see docs/experiments.md
configs/            settings, LLM profiles and the API key template
docs/               architecture, framework, agent and LLM layer design
tests/
  fakes.py          in-memory Data Agent stand-in
  fakes_scripted.py scripted Answering and Validate stand-ins
  fixtures/         small csv and geojson datasets
  contract/         Data Agent conformance suite
  answering/        Answering Agent tests with a scripted model session
  experiment/       method and runner tests on synthetic panels
  validation/       Validate Agent tests with scripted interpreters and model sessions
  llm/              adapter tests, and live vendor tests deselected by default
data/               benchmark downloads from experiments/get_data.py, gitignored
secrets/            API keys, gitignored
runs/               saved task contexts, gitignored
```

## QTroute Singapore Data Agent

`geoqa/data_agent/` provides a Singapore implementation of GeoQA's structured
`DataAgent` contract and an optional HTTP adapter. Its `/query` and `/fetch`
routes implement explicit, provenance-bearing data access. Its `/ask` route is
a separate proxy to a running QTroute Singapore backend; it does not replace
the GeoQA `Answering → Validate` quality-gated pipeline. See
[`geoqa/data_agent/README.md`](geoqa/data_agent/README.md) for the catalog,
configuration, and endpoints.
