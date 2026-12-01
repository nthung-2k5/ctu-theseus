# syntax=docker/dockerfile:1
# The production web image: the built single-page app served by Caddy, which also proxies /api to the API and the S3
# subdomain to the object store (deploy/Caddyfile). Build from the REPOSITORY ROOT (the build reads schema/):
#
#     docker build -f web/Dockerfile -t omnitrain-web .

ARG BUN_VERSION=1.4.2
ARG CADDY_VERSION=2.10.2

FROM oven/bun:${BUN_VERSION} AS build
WORKDIR /src/web
COPY web/package.json web/bun.lock ./
RUN bun install --frozen-lockfile
# The API client is generated from schema/openapi.json and the task registry is read from schema/ (prebuild).
COPY schema /src/schema
COPY web ./
RUN bun run build

FROM caddy:${CADDY_VERSION}-alpine
COPY --from=build /src/web/dist /srv
COPY deploy/Caddyfile /etc/caddy/Caddyfile
