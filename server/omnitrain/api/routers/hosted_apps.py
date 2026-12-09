"""Hosted apps (services/published_apps.py): the owner's switch under /api, and the public files under /apps.

GET/PUT/DELETE /api/runs/{run_id}/app reads, publishes and unpublishes a run's app; POST .../app/new-link replaces
its link. GET /apps/{token}/{path} serves the app's files to anyone with the link. That route is not under /api: it
is meant for the hosted-apps origin (OMNITRAIN_APPS_URL), where Caddy serves the unpacked files itself and forwards
only a miss here.
"""

import asyncio
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, HTTPException
from fastapi import Path as PathParam
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse, Response

from omnitrain.api.deps import RunDep, SessionDep, UserId
from omnitrain.schemas.serving import PublishedAppOut, RunAppResponse
from omnitrain.services import published_apps

router = APIRouter(tags=["hosted-apps"])
public_router = APIRouter(include_in_schema=False)


async def _response(session: SessionDep, run: RunDep) -> RunAppResponse:
    state = await published_apps.get_state(session, run.id)
    reason = await published_apps.unavailable_reason(session, run)
    url = published_apps.app_url(state.row.token) if state else None
    app = (
        PublishedAppOut(
            url=url,
            status=state.status,
            failed_message=state.failed_message,
            export_id=state.row.export_id,
            created_at=state.row.created_at,
        )
        if state and url
        else None
    )
    return RunAppResponse(app=app, unavailable_reason=reason)


@router.get("/runs/{run_id}/app", response_model=RunAppResponse)
async def get_run_app(run: RunDep, session: SessionDep) -> RunAppResponse:
    return await _response(session, run)


@router.put("/runs/{run_id}/app", response_model=RunAppResponse)
async def publish_run_app(run: RunDep, session: SessionDep, user_id: UserId) -> RunAppResponse:
    """Publish the run's app (idempotent). The app is building until its PWA export is ready."""
    reason = await published_apps.unavailable_reason(session, run)
    if reason:
        raise HTTPException(409, reason)
    await published_apps.publish(session, run, user_id)
    return await _response(session, run)


@router.post("/runs/{run_id}/app/new-link", response_model=RunAppResponse)
async def renew_run_app_link(run: RunDep, session: SessionDep) -> RunAppResponse:
    """Replace the link; the old one stops working at once."""
    state = await published_apps.get_state(session, run.id)
    if state is None:
        raise HTTPException(404, "This run's app is not published")
    await published_apps.new_link(session, state)
    return await _response(session, run)


@router.delete("/runs/{run_id}/app", status_code=204)
async def unpublish_run_app(run: RunDep, session: SessionDep) -> None:
    state = await published_apps.get_state(session, run.id)
    if state is not None:
        await published_apps.unpublish(session, state)


# -- Public files ----------------------------------------------------------------------------------

Token = Annotated[str, PathParam(pattern=published_apps.TOKEN_PATTERN)]

_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".json": "application/json",
    ".webmanifest": "application/manifest+json",
    ".svg": "image/svg+xml",
    ".txt": "text/plain; charset=utf-8",
    ".md": "text/plain; charset=utf-8",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".gif": "image/gif",
    ".wav": "audio/wav",
    ".csv": "text/csv; charset=utf-8",
}
# The same headers Caddy adds (deploy/Caddyfile): the token is in the path, so no Referer; every file is re-checked
# (a new build replaces it under the same name), and the service worker keeps the offline copy anyway.
HEADERS = {
    "Cache-Control": "no-cache",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "X-Robots-Tag": "noindex",
}

_NOT_READY = """<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport"
content="width=device-width, initial-scale=1"><meta http-equiv="refresh" content="15"><title>Preparing the app</title>
</head><body style="font-family:system-ui,sans-serif;max-width:32rem;margin:4rem auto;padding:0 1rem">
<h1>The app is being prepared</h1><p>This usually takes a minute. The page reloads by itself.</p></body></html>"""


@public_router.api_route("/apps/{token}", methods=["GET", "HEAD"])
async def hosted_app_root(token: Token) -> RedirectResponse:
    return RedirectResponse(f"/apps/{token}/", status_code=308)


@public_router.api_route("/apps/{token}/{path:path}", methods=["GET", "HEAD"])
async def hosted_app_file(token: Token, path: str, session: SessionDep) -> Response:
    export, published = await published_apps.ready_export_for_token(session, token)
    if not published:
        raise HTTPException(404, "Not found")
    if export is None:
        return HTMLResponse(_NOT_READY, status_code=503, headers={**HEADERS, "Retry-After": "15"})
    folder = await published_apps.materialize(token, export)
    file = await asyncio.to_thread(published_apps.file_in, folder, path)
    if file is None:
        raise HTTPException(404, "Not found")
    return FileResponse(file, media_type=_media_type(file), headers=HEADERS)


def _media_type(file: Path) -> str:
    return _TYPES.get(file.suffix.lower(), "application/octet-stream")
