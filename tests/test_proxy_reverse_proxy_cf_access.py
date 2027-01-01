"""Tests for Reverse Proxy / Cloudflare Access dashboard and settings invariant (HEADROOM-INV-2)."""

from __future__ import annotations

import pytest
from starlette.requests import Request
from headroom.proxy.server import (
    _request_can_view_dashboard_metadata,
)
from headroom.proxy.forwarded_headers import (
    load_trusted_dashboard_client_cidrs,
)


def _make_http_request(
    path: str = "/dashboard/settings",
    host: str = "headroom.ptdev.vip",
    client_ip: str = "172.20.0.1",
    headers: dict[str, str] | None = None,
) -> Request:
    raw_headers = [(b"host", host.encode("utf-8"))]
    if headers:
        for k, v in headers.items():
            raw_headers.append((k.lower().encode("utf-8"), v.encode("utf-8")))

    scope = {
        "type": "http",
        "method": "GET",
        "path": path,
        "headers": raw_headers,
        "client": (client_ip, 54321),
        "scheme": "https",
    }
    return Request(scope)


def test_cf_access_authenticated_viewer_allowed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HEADROOM_PROXY_TRUSTED_GATEWAY_CIDRS", "172.16.0.0/12,10.0.0.0/8,192.168.0.0/16")
    monkeypatch.setenv("HEADROOM_PROXY_TRUSTED_DASHBOARD_CLIENT_CIDRS", "172.16.0.0/12,10.0.0.0/8,192.168.0.0/16")
    monkeypatch.setenv("HEADROOM_PROXY_TOKEN", "test-token-123")

    req = _make_http_request(
        path="/dashboard/settings",
        host="headroom.ptdev.vip",
        client_ip="172.20.0.1",
        headers={
            "cf-access-authenticated-user-email": "vmphuongit@gmail.com",
            "cf-access-jwt-assertion": "valid.jwt.token",
        },
    )
    cidrs = load_trusted_dashboard_client_cidrs()
    assert _request_can_view_dashboard_metadata(req, cidrs) is True


def test_cf_access_from_untrusted_peer_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HEADROOM_PROXY_TRUSTED_GATEWAY_CIDRS", "172.16.0.0/12,10.0.0.0/8,192.168.0.0/16")
    monkeypatch.setenv("HEADROOM_PROXY_TRUSTED_DASHBOARD_CLIENT_CIDRS", "172.16.0.0/12,10.0.0.0/8,192.168.0.0/16")
    monkeypatch.setenv("HEADROOM_PROXY_TOKEN", "test-token-123")

    # Untrusted external IP attempting to spoof CF Access header
    req = _make_http_request(
        path="/dashboard/settings",
        host="headroom.ptdev.vip",
        client_ip="203.0.113.5",
        headers={
            "cf-access-authenticated-user-email": "attacker@evil.com",
            "cf-access-jwt-assertion": "fake.jwt.token",
        },
    )
    cidrs = load_trusted_dashboard_client_cidrs()
    assert _request_can_view_dashboard_metadata(req, cidrs) is False


def test_untrusted_domain_without_ip_literal_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HEADROOM_PROXY_TRUSTED_GATEWAY_CIDRS", "172.16.0.0/12,10.0.0.0/8,192.168.0.0/16")
    monkeypatch.setenv("HEADROOM_PROXY_TRUSTED_DASHBOARD_CLIENT_CIDRS", "172.16.0.0/12,10.0.0.0/8,192.168.0.0/16")
    monkeypatch.setenv("HEADROOM_PROXY_TOKEN", "test-token-123")

    req = _make_http_request(
        path="/dashboard/settings",
        host="evil.attacker.com",
        client_ip="172.20.0.1",
        headers={
            "cf-access-authenticated-user-email": "vmphuongit@gmail.com",
            "cf-access-jwt-assertion": "valid.jwt.token",
        },
    )
    cidrs = load_trusted_dashboard_client_cidrs()
    assert _request_can_view_dashboard_metadata(req, cidrs) is False


def test_cf_access_missing_jwt_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HEADROOM_PROXY_TRUSTED_GATEWAY_CIDRS", "172.16.0.0/12,10.0.0.0/8,192.168.0.0/16")
    monkeypatch.setenv("HEADROOM_PROXY_TRUSTED_DASHBOARD_CLIENT_CIDRS", "172.16.0.0/12,10.0.0.0/8,192.168.0.0/16")
    monkeypatch.setenv("HEADROOM_PROXY_TOKEN", "test-token-123")

    # Only email provided without JWT assertion
    req = _make_http_request(
        path="/dashboard/settings",
        host="headroom.ptdev.vip",
        client_ip="172.20.0.1",
        headers={
            "cf-access-authenticated-user-email": "vmphuongit@gmail.com",
        },
    )
    cidrs = load_trusted_dashboard_client_cidrs()
    assert _request_can_view_dashboard_metadata(req, cidrs) is False


def test_security_gate_allows_cf_access_browser_subresources_and_blocks_foreign_origin_and_admin(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fastapi.testclient import TestClient
    from headroom.proxy.models import ProxyConfig
    from headroom.proxy.server import create_app

    monkeypatch.setenv("HEADROOM_PROXY_TRUSTED_GATEWAY_CIDRS", "172.16.0.0/12")
    monkeypatch.setenv("HEADROOM_PROXY_TRUSTED_HOSTS", "headroom.ptdev.vip")
    monkeypatch.setenv("HEADROOM_PROXY_TOKEN", "test-token-123")
    monkeypatch.delenv("HEADROOM_WS_ORIGINS", raising=False)
    monkeypatch.delenv("HEADROOM_CORS_ORIGINS", raising=False)

    app = create_app(
        ProxyConfig(
            host="0.0.0.0",
            proxy_token="test-token-123",
            optimize=False,
            cache_enabled=False,
            rate_limit_enabled=False,
            cost_tracking_enabled=False,
            log_requests=False,
        )
    )
    client = TestClient(app, base_url="https://headroom.ptdev.vip", client=("172.20.0.1", 54321))
    cf_headers = {
        "cf-access-authenticated-user-email": "vmphuongit@gmail.com",
        "cf-access-jwt-assertion": "valid.jwt.token",
    }

    # Same-origin XHR from /dashboard (browser provenance without Origin) passes both Step 0 & Step 1
    stats_res = client.get(
        "/stats",
        headers={
            **cf_headers,
            "Sec-Fetch-Site": "same-origin",
            "Sec-Fetch-Mode": "cors",
            "Referer": "https://headroom.ptdev.vip/dashboard",
        },
    )
    assert stats_res.status_code == 200
    assert "recent_requests" in stats_res.json()

    # Cross-origin browser request through the gateway is still refused with 403 at Step 0
    csrf_res = client.post(
        "/v1/messages",
        content='{"model":"claude-sonnet-4-6","max_tokens":8,"messages":[{"role":"user","content":"hi"}]}',
        headers={
            **cf_headers,
            "Content-Type": "text/plain",
            "Origin": "https://evil.attacker.com",
        },
    )
    assert csrf_res.status_code == 403

    # Loopback-only admin/debug endpoints remain 404 even to CF-authenticated gateway peers
    admin_res = client.get("/debug/tasks", headers=cf_headers)
    assert admin_res.status_code == 404
