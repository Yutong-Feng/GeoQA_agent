# GeoQA Validate API

The HTTP API exposes the original GeoQA Validate Agent for method-produced answers. A caller
may submit a declarative reading or ask the reference-blind reader to construct one from the
question, claims, and source schemas. The service recomputes checks through the Data Agent;
request payloads cannot execute Python code.

## Configuration

The default model profile is `gpt-6-luna` for both reading and adjudication, configured in
`configs/llm.toml`. Set `GEOQA_VALIDATE_API_KEYS` to a private TOML file containing
`model_center_client = "..."`. Keep that file out of Git. The gateway URL can be changed in
`configs/llm.toml` or by supplying another config path through `GEOQA_VALIDATE_LLM_CONFIG`.

## Start

Install project dependencies, place source files beneath `data_agent/singapore` (or set
`GEOQA_VALIDATE_DATA_DIR`), and create the private key file. Then run:

```bash
scripts/start_validate_api.sh
```

The service listens on `127.0.0.1:18100` by default. Set `GEOQA_VALIDATE_HOST` and
`GEOQA_VALIDATE_PORT` to change the bind address and port. Request records are written to
`experiment-validate/01_baseline/api-runs` by default; set `GEOQA_VALIDATE_RUNS_DIR` to change
that location.

## Endpoints

- `GET /health` reports readiness and loaded dataset information.
- `POST /v1/review` validates a supplied structured reading.
- `POST /v1/review-auto` asks the configured reader to generate checks, then runs the same
  local validation implementation.
- `GET /openapi.json` returns the API schema.

Every request and response is retained in the configured runs directory. The reader receives
source schemas and claim statements; deterministic checks run locally against configured data.
A generated reading is an interpretation plan and is not itself validation evidence.
