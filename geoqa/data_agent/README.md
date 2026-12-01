# QTroute Singapore Data Agent

A backend adapter for the GeoQA `DataAgent` contract. It reads files from the
QTroute Singapore data collection and provides catalog, schema, query, and
provenance replay. It needs no model credentials.

## Run locally

From the repository root, using Python 3.13:

```bash
python3.13 -m venv .venv
.venv/bin/pip install -e . -r geoqa/data_agent/requirements.txt
.venv/bin/uvicorn geoqa.data_agent.api:app --host 127.0.0.1 --port 8080
```

The source checkout includes a Singapore NEA rainfall snapshot from
[data.gov.sg](https://data.gov.sg/datasets/d_53ffdaa97e48ce934cf92799d381f3b1/view),
retrieved 2026-11-26. For additional datasets, set `QTROUTE_SINGAPORE_DATA_DIR`
to a directory containing only the Singapore CSV and GeoJSON files you intend
to serve, such as QTroute's `Benchmark/source_data` on your machine. The directory
setting replaces the bundled sample. The client supplies catalog IDs, never file paths.

| Interface | Purpose |
| --- | --- |
| `GET /health` | Service health |
| `GET /datasets` | Singapore dataset catalog |
| `GET /datasets/{dataset}` | Fields and supported time or spatial metadata |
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
