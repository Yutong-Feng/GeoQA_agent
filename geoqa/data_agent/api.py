"""Read-only HTTP interface for the QTroute Singapore Data Agent."""
import json
import os

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse

from geoqa.contracts.data import DataRef, QuerySpec
from .ask import AskRequest, ask_singapore, stream_singapore
from .service import DEFAULT_DATA, SingaporeDataAgent

app = FastAPI(title="QTroute Singapore Data Agent")
agent = SingaporeDataAgent(
    os.getenv("QTROUTE_SINGAPORE_DATA_DIR", str(DEFAULT_DATA)),
    config_path=os.getenv("QTROUTE_SINGAPORE_CATALOG") or None,
)


def _call(operation, argument):
    try:
        return operation(argument)
    except KeyError as exc:
        raise HTTPException(404, "Unknown Singapore dataset") from exc
    except (ValueError, TypeError) as exc:
        raise HTTPException(422, str(exc)) from exc


def _wire(result):
    frame = result.frame
    if hasattr(frame, "crs"):
        data = json.loads(frame.to_json(to_wgs84=True, drop_id=True))
        kind = "geojson"
    else:
        data = json.loads(frame.to_json(orient="records", date_format="iso"))
        kind = "records"
    return {"ref": result.ref.model_dump(mode="json"), "kind": kind, "data": data}


@app.get("/health")
def health():
    return {"status": "ok", "scope": "singapore"}


@app.get("/datasets")
def catalog():
    return agent.catalog()


@app.get("/datasets/{dataset}")
def describe(dataset: str):
    return _call(agent.describe, dataset)


@app.post("/query")
def query(spec: QuerySpec):
    return _wire(_call(agent.query, spec))


@app.post("/fetch")
def fetch(ref: DataRef):
    return _wire(_call(agent.fetch, ref))


@app.post("/ask")
def ask(spec: AskRequest):
    """Answer a natural-language question using QTroute's Singapore index."""
    return ask_singapore(spec)


@app.post("/ask/stream")
def ask_stream(spec: AskRequest):
    """Forward QTroute's native query-tree and execution SSE events."""
    upstream = stream_singapore(spec)

    def events():
        try:
            while chunk := upstream.readline():
                yield chunk
        finally:
            upstream.close()

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
