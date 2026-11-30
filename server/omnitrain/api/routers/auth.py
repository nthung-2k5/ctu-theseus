"""Register / login / refresh / logout / me.

The access token (short-lived JWT) and refresh token (opaque, hashed, rotating) both travel in
HttpOnly cookies, so a native EventSource, which cannot set an Authorization header, is
authenticated with no extra machinery.

Login and registration are rate limited BEFORE any password is hashed: argon2 runs on two threads, so
without a limit a burst of requests would queue every real sign-in behind it (and guess passwords freely).
"""

import uuid

import sqlalchemy as sa
from fastapi import APIRouter, HTTPException, Request, Response
from fastapi.responses import JSONResponse
from sqlalchemy.exc import IntegrityError

from omnitrain.api.deps import (
    ACCESS_COOKIE,
    REFRESH_COOKIE,
    SessionDep,
    UserId,
    client_ip,
    enforce_rate_limit,
)
from omnitrain.api.errors import envelope
from omnitrain.auth import rate_limit
from omnitrain.auth import refresh as refresh_tokens
from omnitrain.auth.jwt import create_access_token
from omnitrain.auth.password import DUMMY_HASH, hash_password, verify_password
from omnitrain.db.models import User
from omnitrain.schemas.auth import LoginBody, RegisterBody, UserResponse
from omnitrain.settings import get_settings

router = APIRouter(prefix="/auth", tags=["auth"])

# Sign-in attempts from one address, right or wrong.
LOGIN_PER_IP_MAX = 20
LOGIN_PER_IP_WINDOW_SECONDS = 60
# FAILED sign-ins to one account, from anywhere. Someone can use this to lock an account out for the window,
# which is the price of stopping a password being guessed from many addresses.
LOGIN_FAILURES_PER_EMAIL_MAX = 10
LOGIN_FAILURES_PER_EMAIL_WINDOW_SECONDS = 15 * 60
REGISTER_PER_IP_MAX = 5
REGISTER_PER_IP_WINDOW_SECONDS = 60 * 60

_TOO_MANY = "Too many attempts: try again later"

# Scoped to /api/auth (not just /refresh) so the browser also sends it to /logout, which must revoke it.
REFRESH_PATH = "/api/auth"


def _set_cookies(response: Response, user_id: uuid.UUID, refresh_raw: str) -> None:
    s = get_settings()
    response.set_cookie(
        ACCESS_COOKIE,
        create_access_token(user_id),
        max_age=s.access_token_ttl_seconds,
        httponly=True,
        secure=s.cookie_secure,
        samesite="lax",
        path="/",
    )
    response.set_cookie(
        REFRESH_COOKIE,
        refresh_raw,
        max_age=s.refresh_token_ttl_seconds,
        httponly=True,
        secure=s.cookie_secure,
        samesite="strict",
        path=REFRESH_PATH,
    )


def _clear_cookies(response: Response) -> None:
    response.delete_cookie(ACCESS_COOKIE, path="/")
    response.delete_cookie(REFRESH_COOKIE, path=REFRESH_PATH)


def _promote_if_bootstrap_admin(user: User) -> None:
    """Promote (never demote) an account whose email is listed in OMNITRAIN_ADMIN_EMAILS."""
    if user.role != "admin" and user.email in get_settings().admin_email_set:
        user.role = "admin"


@router.post("/register", status_code=201, response_model=UserResponse)
async def register(body: RegisterBody, request: Request, response: Response, session: SessionDep) -> UserResponse:
    enforce_rate_limit(
        f"register:ip:{client_ip(request)}", REGISTER_PER_IP_MAX, REGISTER_PER_IP_WINDOW_SECONDS, _TOO_MANY
    )
    user = User(
        name=body.name.strip(), email=body.email.strip().lower(), password_hash=await hash_password(body.password)
    )
    _promote_if_bootstrap_admin(user)
    session.add(user)
    try:
        await session.flush()
    except IntegrityError:
        await session.rollback()
        raise HTTPException(409, "An account with this email already exists") from None
    await session.refresh(user)
    refresh_raw, _ = await refresh_tokens.issue(session, user.id)
    await session.commit()
    _set_cookies(response, user.id, refresh_raw)
    return UserResponse(user=user)


@router.post("/login", response_model=UserResponse)
async def login(body: LoginBody, request: Request, response: Response, session: SessionDep) -> UserResponse:
    email = body.email.strip().lower()
    enforce_rate_limit(f"login:ip:{client_ip(request)}", LOGIN_PER_IP_MAX, LOGIN_PER_IP_WINDOW_SECONDS, _TOO_MANY)
    # Keyed whether or not the account exists, so the limit reveals nothing about who has one.
    failures_key = f"login:email:{email}"
    enforce_rate_limit(failures_key, LOGIN_FAILURES_PER_EMAIL_MAX, LOGIN_FAILURES_PER_EMAIL_WINDOW_SECONDS, _TOO_MANY)
    user = (await session.execute(sa.select(User).where(User.email == email))).scalar_one_or_none()
    # Always run one verification, so response time does not reveal whether the email exists.
    ok = await verify_password(user.password_hash if user else DUMMY_HASH, body.password)
    if user is None or not ok:
        raise HTTPException(401, "Invalid email or password")
    rate_limit.refund(failures_key)  # only failures count against an account
    if user.disabled_at is not None:
        raise HTTPException(403, "This account has been disabled")
    _promote_if_bootstrap_admin(user)
    refresh_raw, _ = await refresh_tokens.issue(session, user.id)
    await session.commit()
    _set_cookies(response, user.id, refresh_raw)
    return UserResponse(user=user)


@router.post("/refresh", status_code=204)
async def refresh_session(request: Request, session: SessionDep) -> Response:
    raw = request.cookies.get(REFRESH_COOKIE)
    if not raw:
        raise HTTPException(401, "No refresh token")
    try:
        user_id, new_raw = await refresh_tokens.rotate(session, raw)
    except refresh_tokens.InvalidRefreshToken:
        expired = JSONResponse(envelope(401, "Session expired, please sign in again"), 401)
        _clear_cookies(expired)
        return expired
    account = await session.get(User, user_id)
    if account is None or account.disabled_at is not None:
        # Disabling revokes the refresh tokens, so this is only reachable if one was issued in the race.
        await refresh_tokens.revoke_all_for_user(session, user_id)
        await session.commit()
        disabled = JSONResponse(envelope(401, "Session expired, please sign in again"), 401)
        _clear_cookies(disabled)
        return disabled
    await session.commit()
    out = Response(status_code=204)
    _set_cookies(out, user_id, new_raw)
    return out


@router.post("/logout", status_code=204)
async def logout(request: Request, session: SessionDep) -> Response:
    raw = request.cookies.get(REFRESH_COOKIE)
    if raw:
        await refresh_tokens.revoke(session, raw)
        await session.commit()
    out = Response(status_code=204)
    _clear_cookies(out)
    return out


@router.get("/me", response_model=UserResponse)
async def get_me(user_id: UserId, session: SessionDep) -> UserResponse:
    user = await session.get(User, user_id)
    if user is None:
        raise HTTPException(401, "Account no longer exists")
    return UserResponse(user=user)
