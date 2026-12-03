# Tests for X-Forwarded-For handling
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import PlainTextResponse
from starlette.routing import Route
from starlette.testclient import TestClient
from uvicorn.middleware.proxy_headers import ProxyHeadersMiddleware

from api.rate_limit import get_client_id


async def _client_ip_endpoint(request: Request) -> PlainTextResponse:
    return PlainTextResponse(get_client_id(request))


def _app_with_proxy(trusted_hosts: list[str]) -> ProxyHeadersMiddleware:
    app = Starlette(routes=[Route("/", _client_ip_endpoint)])
    return ProxyHeadersMiddleware(app, trusted_hosts=trusted_hosts)


def test_forwarded_for_is_used_when_peer_is_trusted():
    client = TestClient(_app_with_proxy(["127.0.0.1"]), client=("127.0.0.1", 12345))

    response = client.get("/", headers={"X-Forwarded-For": "203.0.113.7"})

    assert response.text == "203.0.113.7"


def test_forwarded_for_is_ignored_when_peer_is_not_trusted():
    client = TestClient(_app_with_proxy(["127.0.0.1"]), client=("198.51.100.9", 12345))

    response = client.get("/", headers={"X-Forwarded-For": "203.0.113.7"})

    assert response.text == "198.51.100.9"


def test_forwarded_for_ignores_spoofed_leftmost_value():
    client = TestClient(_app_with_proxy(["127.0.0.1"]), client=("127.0.0.1", 12345))

    response = client.get("/", headers={"X-Forwarded-For": "1.2.3.4, 203.0.113.7"})

    assert response.text == "203.0.113.7"
