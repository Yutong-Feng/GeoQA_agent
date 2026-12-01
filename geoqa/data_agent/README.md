# QTroute Singapore Data Agent

A backend adapter for the GeoQA `DataAgent` contract. It reads files from the
QTroute Singapore data collection and provides catalog, schema, query, and
provenance replay. It also forwards natural-language questions to a QTroute
backend with the Singapore runtime loaded. Model credentials stay in QTroute.

## Run locally

From the repository root, using Python 3.13:

```bash
python3.13 -m venv .venv
.venv/bin/pip install -e . -r geoqa/data_agent/requirements.txt
.venv/bin/uvicorn geoqa.data_agent.api:app --host 127.0.0.1 --port 8080
```

The source checkout includes a Singapore NEA rainfall snapshot from
[data.gov.sg](https://data.gov.sg/datasets/d_53ffdaa97e48ce934cf92799d381f3b1/view),
retrieved 2026-11-26. By default only this dataset is exposed.

## Configure additional Singapore datasets

Use an existing QTroute Singapore data directory and a TOML catalog:

```bash
export QTROUTE_SINGAPORE_DATA_DIR="/path/to/Benchmark/source_data"
export QTROUTE_SINGAPORE_CATALOG="$PWD/geoqa/data_agent/catalog.example.toml"
.venv/bin/uvicorn geoqa.data_agent.api:app --host 127.0.0.1 --port 8080
```

Each `[datasets.<id>]` entry registers one file relative to the data directory.
Add entries for Singapore CSV or GeoJSON sources you intend to serve. A dataset
can declare `description`, `time_field`, `time_format`, and per-field `units`.
Clients use the catalog ID. The server rejects files outside the configured
directory. Restart the service when you change the catalog. The example
catalog opens rainfall, fire stations and planning region boundaries when
those files are present.

| Interface | Purpose |
| --- | --- |
| `GET /health` | Service health |
| `GET /datasets` | Singapore dataset catalog |
| `GET /datasets/{dataset}` | Fields and supported time or spatial metadata |
| `POST /ask` | Ask a natural-language question against QTroute Singapore |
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

The bundled data is a small example. The adapter exposes a structured data
interface. QTroute's question answering UI, query tree, JEV and model weights
are outside this integration.

For a time window, include `"time_window":{"start":"2024-01-01T00:00:00","end":"2025-01-01T00:00:00"}`
in the rainfall query. For vector data, set `spatial` to an object with
`predicate` (`within` or `intersects`), a GeoJSON `geometry`, and its `crs`.
Use `GET /datasets/{dataset}` to check the actual fields before filtering.

## Ask a question in natural language

Start QTroute and confirm its `GET /api/v1/datasets` lists `singapore`. Configure
the adapter with the base URL reachable from its process, then restart it:

```bash
export QTROUTE_BACKEND_URL=http://127.0.0.1:18080
.venv/bin/uvicorn geoqa.data_agent.api:app --host 127.0.0.1 --port 8080
```

```bash
curl -X POST http://127.0.0.1:8080/ask -H 'Content-Type: application/json' \
  -d '{"question":"What fire stations are in central Singapore?","mode":"fast"}'
```

Only `question` is required. `mode` accepts `fast` or `report`. The adapter fixes
the dataset and region to Singapore. The response is QTroute's query JSON,
including its answer, query ID, and evidence report. The local TOML catalog
controls the adapter's structured `/query` endpoint. The Singapore description
tree and sources used by `/ask` are configured on the QTroute backend.
