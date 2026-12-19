"""Fork policy: HTTP OpenAI requests never inherit the process API key."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

fastapi = pytest.importorskip("fastapi")
httpx = pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from headroom.proxy.server import ProxyConfig, create_app  # noqa: E402

UPSTREAM = "https://api.commandcode.ai/provider/v1"
BODY = {
    "model": "gpt-4o-mini",
    "messages": [{"role": "user", "content": "hello"}],
}
UPSTREAM_RESPONSE = {
    "id": "chatcmpl-test",
    "object": "chat.completion",
    "model": "gpt-4o-mini",
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "hello"},
            "finish_reason": "stop",
        }
    ],
    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
}


@pytest.fixture(autouse=True)
def _allow_python_only_proxy(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HEADROOM_REQUIRE_RUST_CORE", "false")
    monkeypatch.setenv("OPENAI_API_KEY", "env-key")


def _make_config(upstream: str = UPSTREAM) -> ProxyConfig:
    return ProxyConfig(
        optimize=False,
        cache_enabled=False,
        rate_limit_enabled=False,
        openai_api_url=upstream,
    )


def _install_retry_capture(client: TestClient) -> dict[str, Any]:
    captured: dict[str, Any] = {}

    async def _retry(method: str, url: str, headers: dict[str, str], body: dict, **kwargs: Any):
        captured.update(method=method, url=url, headers=dict(headers), body=body, kwargs=kwargs)
        return httpx.Response(
            200,
            json=UPSTREAM_RESPONSE,
            request=httpx.Request(method, url),
        )

    client.app.state.proxy._retry_request = _retry
    return captured


def _assert_no_auth(headers: dict[str, str]) -> None:
    lower_headers = {key.lower(): value for key, value in headers.items()}
    assert "authorization" not in lower_headers
    assert "api-key" not in lower_headers
    assert "env-key" not in repr(headers)


@pytest.mark.parametrize(
    "upstream",
    [
        UPSTREAM,
        "https://api.openai.com/v1",
        "http://gateway.example/v1",
        "https://gateway.example:8443/v1",
    ],
)
def test_buffered_openai_request_does_not_inherit_process_api_key(upstream: str) -> None:
    app = create_app(_make_config(upstream))

    with TestClient(app) as client:
        captured = _install_retry_capture(client)
        response = client.post("/v1/chat/completions", json={**BODY, "stream": False})

    assert response.status_code == 200, response.text
    assert captured["url"].startswith(upstream)
    _assert_no_auth(captured["headers"])


def test_streaming_openai_request_does_not_inherit_process_api_key() -> None:
    app = create_app(_make_config())
    captured: dict[str, Any] = {}

    async def _upstream(request: httpx.Request) -> httpx.Response:
        captured["headers"] = dict(request.headers)
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=b"data: [DONE]\n\n",
            request=request,
        )

    with TestClient(app) as client:
        client.app.state.proxy.http_client = httpx.AsyncClient(
            transport=httpx.MockTransport(_upstream)
        )
        response = client.post("/v1/chat/completions", json={**BODY, "stream": True})

    assert response.status_code == 200
    _assert_no_auth(captured["headers"])


def test_buffered_openai_responses_does_not_inherit_process_api_key() -> None:
    app = create_app(_make_config())

    with TestClient(app) as client:
        captured = _install_retry_capture(client)
        response = client.post(
            "/v1/responses",
            json={"model": "gpt-4o-mini", "input": "hello", "stream": False},
        )

    assert response.status_code == 200, response.text
    _assert_no_auth(captured["headers"])


def test_buffered_grok_responses_does_not_receive_openai_process_key() -> None:
    app = create_app(_make_config("https://api.openai.com/v1"))

    with TestClient(app) as client:
        captured = _install_retry_capture(client)
        response = client.post(
            "/v1/responses",
            headers={"x-xai-token-auth": "xai-grok-cli"},
            json={"model": "gpt-4o-mini", "input": "hello", "stream": False},
        )

    assert response.status_code == 200, response.text
    assert captured["url"].startswith("https://api.x.ai/")
    _assert_no_auth(captured["headers"])


@pytest.mark.parametrize(
    ("header_name", "header_value"),
    [("Authorization", "Bearer client-key"), ("api-key", "client-key")],
)
def test_openai_http_request_preserves_client_credentials(
    header_name: str,
    header_value: str,
) -> None:
    app = create_app(_make_config())

    with TestClient(app) as client:
        captured = _install_retry_capture(client)
        response = client.post(
            "/v1/chat/completions",
            json={**BODY, "stream": False},
            headers={header_name: header_value},
        )

    assert response.status_code == 200, response.text
    lower_headers = {key.lower(): value for key, value in captured["headers"].items()}
    assert lower_headers[header_name.lower()] == header_value
    assert "env-key" not in repr(lower_headers)
    if header_name.lower() == "api-key":
        assert "authorization" not in lower_headers
    else:
        assert lower_headers["authorization"] == header_value


def _capture_upstream(client: TestClient, captured: dict[str, Any], payload: dict) -> None:
    async def _upstream(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["headers"] = dict(request.headers)
        return httpx.Response(200, json=payload, request=request)

    client.app.state.proxy.http_client = httpx.AsyncClient(transport=httpx.MockTransport(_upstream))


@pytest.mark.parametrize(
    ("path", "body"),
    [
        ("/v1/chat/completions", {**BODY, "stream": False}),
        ("/v1/responses", {"model": "gpt-4o-mini", "input": "hello", "stream": False}),
    ],
)
def test_requests_above_compression_threshold_do_not_inherit_process_api_key(
    monkeypatch: pytest.MonkeyPatch, path: str, body: dict
) -> None:
    from headroom.proxy import request_limit_policy

    monkeypatch.setattr(request_limit_policy, "COMPRESSION_BODY_MAX_BYTES", 16)
    app = create_app(_make_config())
    captured: dict[str, Any] = {}

    with TestClient(app) as client:
        _capture_upstream(client, captured, UPSTREAM_RESPONSE)
        response = client.post(path, json=body)

    assert response.status_code == 200, response.text
    assert captured["url"].startswith(UPSTREAM)
    _assert_no_auth(captured["headers"])


def test_responses_follow_up_does_not_inherit_process_api_key() -> None:
    app = create_app(_make_config())
    captured: dict[str, Any] = {}

    with TestClient(app) as client:
        _capture_upstream(client, captured, {"id": "resp_1", "status": "completed"})
        response = client.get("/v1/responses/resp_1")

    assert response.status_code == 200, response.text
    assert captured["url"] == f"{UPSTREAM}/responses/resp_1"
    _assert_no_auth(captured["headers"])


@pytest.mark.parametrize(
    "sub_path",
    ["../files", "resp_1/../../models", "%2e%2e/files", "%252e%252e/files", "..%5Cfiles"],
)
def test_responses_follow_up_dot_segments_get_no_process_api_key(sub_path: str) -> None:
    from headroom.providers.openai_responses import handle_openai_responses_subpath

    captured: dict[str, Any] = {}

    async def _upstream(request: httpx.Request) -> httpx.Response:
        captured["headers"] = dict(request.headers)
        return httpx.Response(200, json={}, request=request)

    async def _empty_body() -> dict[str, Any]:
        return {"type": "http.request", "body": b"", "more_body": False}

    request = fastapi.Request(
        {"type": "http", "method": "GET", "path": "/", "query_string": b"", "headers": []},
        receive=_empty_body,
    )

    async def _forward() -> Any:
        async with httpx.AsyncClient(transport=httpx.MockTransport(_upstream)) as http_client:
            return await handle_openai_responses_subpath(
                http_client, request, "https://api.openai.com", sub_path
            )

    response = asyncio.run(_forward())
    assert response.status_code == 200
    _assert_no_auth(captured["headers"])
