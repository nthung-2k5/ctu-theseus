"""Login and registration limits, with their real numbers (the shared `app` fixture lifts the per-address ones)."""

import pytest

from omnitrain.api.routers import auth as auth_routes
from omnitrain.auth import rate_limit

PASSWORD = "correct horse battery"
REAL_LIMITS = {
    "LOGIN_PER_IP_MAX": auth_routes.LOGIN_PER_IP_MAX,
    "REGISTER_PER_IP_MAX": auth_routes.REGISTER_PER_IP_MAX,
}


@pytest.fixture
def real_limits(app, monkeypatch):
    for name, value in REAL_LIMITS.items():
        monkeypatch.setattr(auth_routes, name, value)
    rate_limit.reset()
    yield
    rate_limit.reset()


async def register(client, email):
    return await client.post("/api/auth/register", json={"name": "User", "email": email, "password": PASSWORD})


async def login(client, email, password=PASSWORD):
    return await client.post("/api/auth/login", json={"email": email, "password": password})


def test_the_real_limits_are_the_documented_ones():
    assert REAL_LIMITS == {"LOGIN_PER_IP_MAX": 20, "REGISTER_PER_IP_MAX": 5}


async def test_registration_is_limited_per_address(client, real_limits):
    for i in range(5):
        assert (await register(client, f"user{i}@example.com")).status_code == 201

    refused = await register(client, "one-more@example.com")

    assert refused.status_code == 429
    assert int(refused.headers["Retry-After"]) > 0


async def test_sign_in_attempts_are_limited_per_address_even_when_they_succeed(client, real_limits):
    assert (await register(client, "a@example.com")).status_code == 201
    for _ in range(20):
        assert (await login(client, "a@example.com")).status_code == 200

    assert (await login(client, "a@example.com")).status_code == 429


async def test_repeated_failures_lock_one_account_but_not_the_others(client, real_limits, monkeypatch):
    monkeypatch.setattr(auth_routes, "LOGIN_PER_IP_MAX", 10_000)  # the per-account limit on its own
    for email in ("victim@example.com", "other@example.com"):
        assert (await register(client, email)).status_code == 201
    for _ in range(10):
        assert (await login(client, "victim@example.com", "wrong password!")).status_code == 401

    # Even the right password is refused now, and a different spelling of the address is the same account.
    assert (await login(client, "  Victim@Example.com ")).status_code == 429
    assert (await login(client, "other@example.com")).status_code == 200


async def test_successful_sign_ins_never_count_against_the_account(client, real_limits, monkeypatch):
    monkeypatch.setattr(auth_routes, "LOGIN_PER_IP_MAX", 10_000)
    assert (await register(client, "busy@example.com")).status_code == 201

    for _ in range(15):
        assert (await login(client, "busy@example.com")).status_code == 200
    assert (await login(client, "busy@example.com", "wrong password!")).status_code == 401


async def test_a_limited_request_never_reaches_the_password_hasher(client, real_limits, monkeypatch):
    for _ in range(20):
        await login(client, "nobody@example.com", "wrong password!")
    hashed = []

    async def spy(*args):
        hashed.append(args)
        return False

    monkeypatch.setattr(auth_routes, "verify_password", spy)

    assert (await login(client, "nobody@example.com", "wrong password!")).status_code == 429
    assert hashed == []


async def test_a_forwarded_address_header_from_the_client_does_not_buy_a_new_allowance(client, real_limits):
    for i in range(5):
        assert (await register(client, f"user{i}@example.com")).status_code == 201

    response = await client.post(
        "/api/auth/register",
        json={"name": "User", "email": "spoof@example.com", "password": PASSWORD},
        headers={"X-Forwarded-For": "203.0.113.9"},
    )

    assert response.status_code == 429
