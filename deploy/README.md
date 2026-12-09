# Running OmniTrain in production

One Linux host with Docker (Engine 26 or newer, with Compose v2). `docker-compose.prod.yml` runs four services:

| Service | What it is |
|---|---|
| `web` | Caddy: serves the web app, proxies `/api` to the API, and gives the object store its own domain, with TLS |
| `api` | the API, the job queue, training, evaluation, inference and exports (`server/Dockerfile`, target `api`) |
| `postgres` | PostgreSQL 18 |
| `rustfs` | the S3-compatible object store |

Only `web` is reachable from outside. Development uses Aspire (`aspire run`) instead; nothing here changes that.

## Before you start

- **Three domains**, all with DNS records pointing at the host: one for the app (`omnitrain.example.edu`), one for
  the object store (`s3.omnitrain.example.edu`) and one for hosted apps (`OMNITRAIN_APPS_DOMAIN`, by default
  `apps.omnitrain.example.edu`). Browsers download files, show thumbnails and upload models straight from the store
  through signed links, so it needs a public name of its own. Hosted apps are the runs users share with "Share as an
  app": the server serves each one at a public link on that third domain, never on the app's own, so a shared page
  can never use a signed-in user's cookies. Caddy serves them from the `published-apps` volume, which is only a cache
  of the export bundles (no backup needed). Without DNS for it, sharing works but the links do not open.
- **Ports 80 and 443** (TCP, and 443 UDP for HTTP/3) open to the internet, so Caddy can get certificates from Let's
  Encrypt.
- **Disk.** The API image is several gigabytes (PyTorch and its CUDA libraries). Datasets, models and pretrained
  weights come on top; exports need free space about twice their size while they are built.
- **GPU (optional).** Training and inference use the CPU unless you add the GPU override, which needs the NVIDIA driver
  and the [NVIDIA container toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html).
  Without a local GPU you can also attach [remote training workers](../README.md) under Admin → Workers.

## First start

```bash
cd deploy
cp .env.example .env
$EDITOR .env      # domains, passwords, JWT_SECRET, the admin account
docker compose -f docker-compose.prod.yml up -d --build
# with a GPU:
# docker compose -f docker-compose.prod.yml -f docker-compose.gpu.yml up -d --build
docker compose -f docker-compose.prod.yml ps       # wait until api is "healthy"
```

The API applies the database migrations and creates the three storage buckets when it starts. Sign in at
`https://<your app domain>` with `OMNITRAIN_ADMIN_EMAIL` and `OMNITRAIN_ADMIN_PASSWORD`; once the admin account
exists, the password in `.env` is no longer needed. Anyone who can reach the site can register an account.

If something is wrong, `docker compose -f docker-compose.prod.yml logs api` says why. Production refuses to start with
a missing or weak `JWT_SECRET` or the development S3 keys. Inside the container, `/ready` reports each thing the API
needs (database, storage, event writer, job lanes, housekeeping); Compose uses it as the health check.

## Rules that must not be broken

- **Exactly one `api` container.** The job queue, the run events and the live console live in that process. Never scale
  the service or set `WEB_CONCURRENCY`.
- **Keep the bucket names** `theseus-datasets`, `theseus-training` and `theseus-models`. Snapshots store full
  `s3://theseus-datasets/...` addresses, so another name breaks every existing snapshot. (The names are historical.)
- **Keep `JWT_SECRET` and `OMNITRAIN_SECRETS_KEY` safe**, outside this host. Losing them signs everyone out and makes
  saved Hugging Face tokens unreadable (users reconnect). They are not part of a backup.

## Upgrading

```bash
./scripts/backup.sh /srv/backups        # first
git pull
docker compose -f docker-compose.prod.yml up -d --build
```

The new API applies any new migrations when it starts. A training run that was running on this server is marked failed
by a restart (it is never restarted by itself), so upgrade when nothing important is training. Remote workers must run
the same commit as the server.

To check a running deployment from its host (the app, the API through Caddy, the admin sign-in, a signed download
through the store's domain, and the CORS headers uploads need):

```bash
./scripts/smoke.sh
```

## Backups

```bash
./scripts/backup.sh /srv/backups
```

This writes `/srv/backups/<timestamp>/` with a `pg_dump` of the database and a copy of every bucket (using an `rclone`
container). The database is dumped first on purpose: an object added afterwards is merely unused in the backup, never
missing. Copy the folder somewhere other than this host, and run it on a schedule (cron).

To restore (this replaces the database):

```bash
./scripts/restore.sh /srv/backups/<timestamp>
```

**Practise a restore** on a spare machine before you depend on the backups: restore a copy there, sign in, open a
project, download a dataset export and try a prediction.

## Trying it without public DNS

Set `OMNITRAIN_DOMAIN=app.localhost`, `OMNITRAIN_S3_DOMAIN=s3.localhost`, `OMNITRAIN_APPS_DOMAIN=apps.localhost` and
`OMNITRAIN_TLS=tls internal` in `.env` (browsers and curl resolve `*.localhost` to this machine). Caddy then signs the
certificates itself, so the browser warns once; accept the warning for **every** domain, or downloads from the second
one fail silently. A phone will not trust these certificates, so a hosted app can only be tried on this machine.
