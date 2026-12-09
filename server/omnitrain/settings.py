"""Environment-driven settings.

Dev-only fallbacks exist for local runs, and only when ENVIRONMENT=development says that is what this is.
Anything else, including no ENVIRONMENT at all or a typo, fails at startup on a missing required value instead
of silently pointing at a local Postgres/S3 or signing tokens with a known secret.
"""

import os
from functools import lru_cache
from pathlib import Path

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

_DEV_DB = "postgres://theseus:theseus@localhost:5432/theseus"
_DEV_JWT_SECRET = "dev-only-insecure-jwt-secret-change-me"
_DEV_S3_SECRET_KEY = "ctu-omnitrain-secret"
# HS256 wants a key at least as long as its digest.
MIN_JWT_SECRET_BYTES = 32


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", populate_by_name=True)

    # Fails closed: unset means "not development".
    environment: str = Field(default="production", validation_alias="ENVIRONMENT")
    # "worker" for a remote training worker (`python -m omnitrain.worker`), which has S3 but no database and
    # signs no tokens. The worker entrypoint sets it; nothing else should.
    role: str = Field(default="server", validation_alias="OMNITRAIN_ROLE")

    database_uri: str = Field(default=_DEV_DB, validation_alias="CTU_OMNITRAIN_DB_URI")

    s3_endpoint: str = Field(default="http://localhost:9000", validation_alias="S3_ENDPOINT")
    # Where the BROWSER can reach the object store, used only to sign the download URLs handed to
    # clients (`storage.get_download_url`). Unset means "same as s3_endpoint", which is right whenever
    # the API can reach S3 at an address the browser can too. It is NOT when the API runs in a container
    # and S3_ENDPOINT is a container-network hostname (Aspire injects http://rustfs.dev.internal:9000):
    # a presigned URL embeds that host, and the browser cannot resolve it.
    s3_public_endpoint: str | None = Field(default=None, validation_alias="S3_PUBLIC_ENDPOINT")
    s3_access_key: str = Field(default="ctu-omnitrain", validation_alias="S3_ACCESS_KEY")
    s3_secret_key: str = Field(default=_DEV_S3_SECRET_KEY, validation_alias="S3_SECRET_KEY")

    jwt_secret: str = Field(default=_DEV_JWT_SECRET, validation_alias="JWT_SECRET")
    # Encrypts third-party tokens users save (the Hugging Face integration) before they reach the database: a
    # Fernet key (`python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"`).
    # Unset, a key is derived from JWT_SECRET, so existing deployments keep working; set it to rotate the
    # two independently. Changing either makes saved tokens unreadable, and users simply reconnect.
    secrets_key: str | None = Field(default=None, validation_alias="OMNITRAIN_SECRETS_KEY")
    access_token_ttl_seconds: int = 15 * 60
    refresh_token_ttl_seconds: int = 30 * 24 * 3600
    # None means Secure cookies everywhere but development, so plain-http local dev still works.
    cookie_secure_override: bool | None = Field(default=None, validation_alias="COOKIE_SECURE")
    # Extra browser origins allowed to make cookie-authenticated writes (comma separated).
    allowed_origins: str = Field(default="", validation_alias="ALLOWED_ORIGINS")
    # Emails (comma separated) that are promoted to role=admin when they register or sign in. This is
    # the only way the first admin comes to exist; promotion never demotes, so removing an email
    # here does not strip an existing admin (do that from the admin users page).
    admin_emails: str = Field(default="", validation_alias="OMNITRAIN_ADMIN_EMAILS")
    # The administrator startup creates when the database has none (services/bootstrap_admin.py). Without a
    # password, development falls back to `dev_admin_password`; anywhere else seeds nothing.
    admin_email: str = Field(default="admin@omnitrain.local", validation_alias="OMNITRAIN_ADMIN_EMAIL")
    admin_password: str = Field(default="", validation_alias="OMNITRAIN_ADMIN_PASSWORD")
    dev_admin_password: str = "admin12345"

    temp_dir: Path = Field(default=Path("/tmp/omnitrain"), validation_alias="TEMP_DIR")
    # Hosted apps (services/published_apps.py): the public origin that serves them, e.g. https://apps.example.com.
    # It must NOT be the web app's own origin, so a hosted page can never act with a signed-in user's cookies. Unset,
    # development serves them from the API's own port on localhost and anything else offers no hosted apps at all.
    apps_url: str | None = Field(default=None, validation_alias="OMNITRAIN_APPS_URL")
    # Where hosted apps are unpacked. In deploy/ it is a volume Caddy serves straight from; it is only a cache of
    # the export bundles in S3, so an empty folder just means the next visit unpacks the app again.
    apps_dir: Path | None = Field(default=None, validation_alias="OMNITRAIN_APPS_DIR")
    inference_model_cache_size: int = Field(default=2, validation_alias="INFERENCE_MODEL_CACHE_SIZE")
    inference_timeout_seconds: int = Field(default=600, validation_alias="INFERENCE_TIMEOUT_SECONDS")
    # Largest bring-your-own model bundle, uploaded or fetched from the Hub. The browser uploads with a single
    # presigned PUT, which S3 caps at 5 GiB, so that is also the default.
    max_custom_model_bytes: int = Field(default=5 * 2**30, validation_alias="MAX_CUSTOM_MODEL_BYTES")

    port: int = Field(default=8000, validation_alias="PORT")
    # Proxies (comma separated addresses) whose X-Forwarded-For is believed. The login and registration limits are
    # per client address, so behind a proxy that is not listed here every user shares the proxy's one allowance.
    forwarded_allow_ips: str = Field(default="127.0.0.1", validation_alias="FORWARDED_ALLOW_IPS")

    # Job runner
    job_poll_interval_seconds: float = 3.0
    job_lease_seconds: int = 300
    inference_concurrency: int = 2
    # A running training run with no heartbeat or event for this long is presumed hung. A backend's training callback
    # beats every few seconds while training, so this only needs to exceed the longest stretch without one
    # (dataset preprocessing).
    run_heartbeat_timeout_seconds: int = 900
    # Remote training workers (jobs/queue.py). A worker is "online" if it called the API within this many seconds;
    # workers poll every few seconds, so this leaves room for a missed poll or two.
    worker_online_seconds: int = 30
    # How long a queued run is held back for an idle online worker before this server trains it itself. It is what
    # stops a worker that is online but not claiming (a bug, a backend it lacks) from stalling the queue.
    remote_claim_grace_seconds: int = 20

    @property
    def is_development(self) -> bool:
        return self.environment.strip().lower() == "development"

    @property
    def cookie_secure(self) -> bool:
        if self.cookie_secure_override is not None:
            return self.cookie_secure_override
        return not self.is_development

    @property
    def allowed_origin_list(self) -> list[str]:
        return [o.strip().rstrip("/") for o in self.allowed_origins.split(",") if o.strip()]

    @property
    def admin_email_set(self) -> frozenset[str]:
        return frozenset(e.strip().lower() for e in self.admin_emails.split(",") if e.strip())

    @property
    def async_database_url(self) -> str:
        """SQLAlchemy needs an explicit asyncpg driver in the URL scheme."""
        url = self.database_uri
        for prefix in ("postgresql://", "postgres://"):
            if url.startswith(prefix):
                return "postgresql+asyncpg://" + url[len(prefix) :]
        return url

    @model_validator(mode="after")
    def _require_outside_development(self) -> "Settings":
        if self.is_development:
            return self
        required = {
            "S3_ENDPOINT": "s3_endpoint",
            "S3_ACCESS_KEY": "s3_access_key",
            "S3_SECRET_KEY": "s3_secret_key",
        }
        if self.role != "worker":
            required |= {"CTU_OMNITRAIN_DB_URI": "database_uri", "JWT_SECRET": "jwt_secret"}
        missing = [env for env, field in required.items() if field not in self.model_fields_set]
        problems = []
        if missing:
            problems.append("Missing required environment variables: " + ", ".join(missing))
        if self.role != "worker" and "JWT_SECRET" not in missing:
            if self.jwt_secret == _DEV_JWT_SECRET:
                problems.append("JWT_SECRET is the development secret, which is public")
            elif len(self.jwt_secret.encode()) < MIN_JWT_SECRET_BYTES:
                problems.append(f"JWT_SECRET must be at least {MIN_JWT_SECRET_BYTES} bytes")
        if "S3_SECRET_KEY" not in missing and self.s3_secret_key == _DEV_S3_SECRET_KEY:
            problems.append("S3_SECRET_KEY is the development key, which is public")
        if problems:
            raise ValueError(
                "; ".join(problems) + f" (ENVIRONMENT is {self.environment!r}; set ENVIRONMENT=development for "
                "local development defaults)"
            )
        return self


@lru_cache
def get_settings() -> Settings:
    s = Settings()
    # s3fs (pandas reads s3:// paths through it) reads the standard AWS_* variables.
    os.environ.setdefault("AWS_ACCESS_KEY_ID", s.s3_access_key)
    os.environ.setdefault("AWS_SECRET_ACCESS_KEY", s.s3_secret_key)
    os.environ.setdefault("AWS_ENDPOINT_URL", s.s3_endpoint)
    os.environ.setdefault("AWS_DEFAULT_REGION", "us-east-1")
    return s
