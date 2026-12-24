# QTroute Singapore Data Agent adapter

A backend adapter for the GeoQA `DataAgent` contract. It reads files from the
QTroute Singapore data collection and provides catalog, schema, query, and
provenance replay. It also forwards natural-language questions to a QTroute
backend with the Singapore runtime loaded. Model credentials stay in QTroute.

The structured `catalog` / `describe` / `query` / `fetch` methods implement
GeoQA's in-process `DataAgent` protocol. The HTTP `POST /ask` route is a
separate convenience proxy to QTroute's answer service; it is not a method of
the `DataAgent` protocol and does not run GeoQA's Answering → Validate quality
gate. Use `geoqa.pipeline.answer_question` with the GeoQA agents when a
quality-gated GeoQA answer is required.

## Run locally

From the repository root, using Python 3.13:

```bash
python3.13 -m venv .venv
.venv/bin/pip install -e . -r geoqa/data_agent/requirements.txt
.venv/bin/uvicorn geoqa.data_agent.api:app --host 127.0.0.1 --port 8080
```

The source checkout includes a small Singapore NEA rainfall snapshot from
[data.gov.sg](https://data.gov.sg/datasets/d_53ffdaa97e48ce934cf92799d381f3b1/view),
retrieved 2026-11-26. When using the bundled directory, only this sample is
exposed. If `QTROUTE_SINGAPORE_DATA_DIR` points at a different directory and
no catalog is provided, the adapter discovers all CSV and GeoJSON files under
that directory. This sample is for exercising the adapter; it is not the full
QTroute Singapore corpus.

## Where to obtain the real Singapore source files

The public [Windmi1l/geoanswer dataset on Hugging Face](https://huggingface.co/datasets/Windmi1l/geoanswer)
contains Singapore question files and a `source_data/` directory. It is a
download/distribution location; this adapter does **not** fetch files from
Hugging Face at runtime. Download the files onto the machine that runs the
adapter, then point `QTROUTE_SINGAPORE_DATA_DIR` at the downloaded directory:

```bash
hf download Windmi1l/geoanswer --repo-type dataset \
  --include 'source_data/*' --local-dir /srv/qtroute-data
export QTROUTE_SINGAPORE_DATA_DIR=/srv/qtroute-data/source_data
```

Install and authenticate the Hugging Face CLI first if needed (`hf auth login`).
Without an explicit catalog, all supported CSV and GeoJSON files in the
downloaded directory are discoverable through the Data Agent endpoints.
The current `source_data/` snapshot contains 138 supported source files.
Structured `/query` reads those local files; natural-language `/ask` and
`/ask/stream` use QTroute's Singapore description tree and query pipeline.

For authoritative source pages and direct downloads, use the original
Singapore Government open-data records:

| Source | Official data page |
| --- | --- |
| SCDF fire station locations | [Fire Stations](https://data.gov.sg/datasets/d_5d3d2c4f3556edb5d8c995f42e603b24/view) |
| URA Master Plan 2025 planning area boundaries | [Master Plan 2025 Planning Area Boundary (No Sea)](https://data.gov.sg/datasets/d_2cc750190544007400b2cfd5d7f53209/view) |
| NEA monthly highest daily rainfall | [Monthly Highest Daily Total](https://data.gov.sg/datasets/d_53ffdaa97e48ce934cf92799d381f3b1/view) |

The rainfall example bundled in this repository is a small snapshot; it is not
currently included in the Hugging Face `source_data/` listing, so obtain an
updated copy from its official data.gov.sg page if you need current values.
The adapter reads local CSV/GeoJSON files and World Bank API JSON snapshots
from its configured directory; it
does not call Hugging Face, data.gov.sg, or a hosted model service while
answering structured `/query` requests.

## Configure additional Singapore datasets

Use an existing QTroute Singapore data directory. Automatic discovery needs no catalog:

```bash
export QTROUTE_SINGAPORE_DATA_DIR="/path/to/Benchmark/source_data"
.venv/bin/uvicorn geoqa.data_agent.api:app --host 127.0.0.1 --port 8080
```

Without `QTROUTE_SINGAPORE_CATALOG`, every CSV, GeoJSON, and supported World
Bank API JSON file under that directory is registered automatically and is available from `GET /datasets`,
`POST /query`, and `POST /fetch`. To assign curated dataset IDs and extra
metadata, set `QTROUTE_SINGAPORE_CATALOG` to a TOML catalog. Each
`[datasets.<id>]` entry registers one existing file relative to the data
directory and can declare `description`, `time_field`, `time_format`, and
per-field `units`. The server rejects files outside the configured directory.
World Bank JSON support expects the API's `[metadata, observations]` shape;
observations are flattened to table columns such as `country_id`,
`country_value`, `date`, and `value`. Other JSON layouts are rejected instead
of being guessed.
The example catalog registers fire stations and planning area boundaries; it
does not generate or substitute missing data.

| Interface | Purpose |
| --- | --- |
| `GET /health` | Service health |
| `GET /datasets` | Singapore dataset catalog |
| `GET /datasets/{dataset}` | Fields and supported time or spatial metadata |
| `POST /ask` | Ask a natural-language question against QTroute Singapore |
| `POST /ask/stream` | Forward QTroute query-tree and execution events as SSE |
| `POST /query` | Run a GeoQA QuerySpec |
| `POST /fetch` | Replay a DataRef against the matching source snapshot |
| `GET /docs` | Interactive API documentation |

```bash
curl http://127.0.0.1:8080/datasets
curl http://127.0.0.1:8080/datasets/rainfall_monthly_highest_daily_total
curl -X POST http://127.0.0.1:8080/query -H 'Content-Type: application/json' \
  -d '{"dataset":"rainfall_monthly_highest_daily_total","aggregate":{"maximum_rainfall_in_a_day":"max"}}'
```

Send the returned `ref` object as the JSON body to `POST /fetch`. A changed
source snapshot is rejected. Table results use JSON records and vector results
use WGS84 GeoJSON. Python callers can instantiate
`geoqa.data_agent.service.SingaporeDataAgent` and receive the native GeoQA
`QueryResult` with its DataFrame or GeoDataFrame.

The bundled rainfall data is a small example. Structured queries read the
files configured for this adapter. The `/ask` route forwards to the separately
running QTroute backend, where the Singapore description tree, source data,
JEV, and model service are configured; none of those backend assets are copied
into this repository by the proxy.

For a time window, include `"time_window":{"start":"2024-01-01T00:00:00","end":"2025-01-01T00:00:00"}`
in the rainfall query. For vector data, set `spatial` to an object with
`predicate` (`within` or `intersects`), a GeoJSON `geometry`, and its `crs`.
Use `GET /datasets/{dataset}` to check the actual fields before filtering.

## Ask a question in natural language

Start a current QTroute backend and confirm its `GET /api/v1/datasets` lists
`singapore`. Configure the adapter with the base URL reachable from its
process, then restart it. The request forwards to the backend's
`POST /api/v1/query`, fixes `dataset_id` to `singapore` and `region` to
`Singapore`, and leaves provider credentials on the QTroute server:

```bash
export QTROUTE_BACKEND_URL=http://127.0.0.1:18080
.venv/bin/uvicorn geoqa.data_agent.api:app --host 127.0.0.1 --port 8080
```

```bash
curl -X POST http://127.0.0.1:8080/ask -H 'Content-Type: application/json' \
  -d '{"question":"What fire stations are in central Singapore?","mode":"fast"}'
```

Only `question` is required. `mode` accepts `fast` or `report`. The adapter
returns the backend's real query JSON, including its answer, query ID, and
evidence report. A backend timeout is returned as HTTP 504; unavailable or
invalid upstream responses are returned as 502/503 errors. The local TOML
catalog controls the structured `/query` endpoint, while the Singapore
description tree and source files used by `/ask` are configured on QTroute.

To receive the same live query-tree and node execution events exposed by the
local QTroute backend, use `/ask/stream` with the same JSON request. The adapter
forwards the upstream SSE frames unchanged, including the final result event:

```bash
curl -N -X POST http://127.0.0.1:8080/ask/stream \
  -H 'Content-Type: application/json' -H 'Accept: text/event-stream' \
  -d '{"question":"What fire stations are in central Singapore?","mode":"fast"}'
```
