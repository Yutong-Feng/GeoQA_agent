# GeoQA Agent

A multi-agent system that answers urban policy questions from a data lake. An Answering Agent drafts answers backed by data queries and statistical experiments, a Validate Agent reviews them, and only answers that pass review reach the user. This repository holds the contracts shared by all agents, the online quality gate, the Answering and Experiment Agents and the test stand-ins. See [docs/architecture.md](docs/architecture.md) for the agent roles and call relations, [docs/framework.md](docs/framework.md) for the framework design, [docs/answering.md](docs/answering.md) and [docs/experiment.md](docs/experiment.md) for the two agents, and [docs/llm.md](docs/llm.md) for model access and LLM profiles.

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
  llm/              chat sessions on Claude, OpenAI and OpenAI-compatible vendors
configs/            settings, LLM profiles and the API key template
docs/               architecture, framework, agent and LLM layer design
tests/
  fakes.py          in-memory Data Agent stand-in
  fakes_scripted.py scripted Answering and Validate stand-ins
  fixtures/         small csv and geojson datasets
  contract/         Data Agent conformance suite
  answering/        Answering Agent tests with a scripted model session
  experiment/       method and runner tests on synthetic panels
  llm/              adapter tests, and live vendor tests deselected by default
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
