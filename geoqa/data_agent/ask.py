"""Forward natural-language requests to QTroute's Singapore runtime."""
import json
import os
from http.client import HTTPResponse
from typing import Literal
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field


class AskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    question: str = Field(min_length=1)
    mode: Literal["fast", "report"] = "fast"


def _upstream_request(spec: AskRequest, *, stream: bool) -> Request:
    base = os.getenv("QTROUTE_BACKEND_URL", "").strip().rstrip("/")
    if not base:
        raise HTTPException(503, "Configure QTROUTE_BACKEND_URL to use natural-language search.")
    parsed = urlsplit(base)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.query or parsed.fragment:
        raise HTTPException(503, "QTROUTE_BACKEND_URL must be an HTTP(S) base URL.")
    payload = {
        "query": spec.question,
        "dataset_id": "singapore",
        "region": "Singapore",
        "mode": spec.mode,
    }
    path = "/api/v1/query/stream?include_result=true" if stream else "/api/v1/query"
    return Request(
        base + path, method="POST",
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Accept": "text/event-stream" if stream else "application/json",
        },
    )


def _open_upstream(request: Request) -> HTTPResponse:
    try:
        return urlopen(request, timeout=600)
    except HTTPError as exc:
        if exc.code == 404:
            raise HTTPException(503, "QTroute has not loaded its Singapore dataset runtime.") from exc
        raise HTTPException(502, f"QTroute returned HTTP {exc.code}. See the QTroute server log.") from exc
    except TimeoutError as exc:
        raise HTTPException(504, "QTroute did not finish the query within the HTTP timeout.") from exc
    except (URLError, ValueError, OSError) as exc:
        raise HTTPException(502, "QTroute is unreachable or returned invalid JSON.") from exc


def ask_singapore(spec: AskRequest) -> dict:
    request = _upstream_request(spec, stream=False)
    with _open_upstream(request) as response:
        try:
            result = json.load(response)
        except (ValueError, OSError) as exc:
            raise HTTPException(502, "QTroute returned invalid JSON.") from exc
    if not isinstance(result, dict) or result.get("dataset_id") != "singapore" or not isinstance(result.get("answer"), str):
        raise HTTPException(502, "QTroute returned an invalid Singapore query result.")
    return result


def stream_singapore(spec: AskRequest) -> HTTPResponse:
    """Open QTroute's native SSE response for transparent event forwarding."""
    response = _open_upstream(_upstream_request(spec, stream=True))
    content_type = response.headers.get_content_type()
    if content_type != "text/event-stream":
        response.close()
        raise HTTPException(502, "QTroute returned a non-SSE response for the streaming query.")
    return response
