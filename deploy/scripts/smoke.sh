#!/usr/bin/env bash
# Checks a running deployment from its own host: the web app, the API through Caddy, the admin sign-in, a signed
# download through the object store's domain, and the CORS headers a browser upload needs. Certificates are not
# verified, so it also works with "tls internal".
. "$(dirname "${BASH_SOURCE[0]}")/_lib.sh"

APP="https://$OMNITRAIN_DOMAIN"
request() {
  curl -sS -k --resolve "$OMNITRAIN_DOMAIN:443:127.0.0.1" --resolve "$OMNITRAIN_S3_DOMAIN:443:127.0.0.1" "$@"
}
fail() { echo "FAIL: $*" >&2; exit 1; }

request -f "$APP/projects" | grep -q 'id="root"' || fail "the web app is not served (with its SPA fallback)"
echo "ok  web app"

status=$(request -o /dev/null -w '%{http_code}' "$APP/api/auth/me")
[ "$status" = 401 ] || fail "/api/auth/me answered $status, expected 401 from the API"
# /ready is not public: outside /api the web app answers.
request -f "$APP/ready" | grep -q 'id="root"' || fail "/ready is reachable from outside"
echo "ok  API through Caddy (/ready is not public)"

compose exec -T api python -c "import urllib.request as u; print(u.urlopen('http://127.0.0.1:8000/ready').read().decode())" \
  || fail "the API is not ready"

if [ -n "${OMNITRAIN_ADMIN_PASSWORD:-}" ]; then
  status=$(request -o /dev/null -w '%{http_code}' -H 'content-type: application/json' \
    -d "{\"email\":\"$OMNITRAIN_ADMIN_EMAIL\",\"password\":\"$OMNITRAIN_ADMIN_PASSWORD\"}" "$APP/api/auth/login")
  [ "$status" = 200 ] || fail "the admin could not sign in ($status)"
  echo "ok  admin sign-in"
fi

url=$(compose exec -T api python -c "
from omnitrain.services import storage
storage.upload_bytes('theseus-models', 'smoke/check.txt', b'omnitrain smoke')
print(storage.get_download_url('theseus-models', 'smoke/check.txt'))" | tr -d '\r' | tail -n 1)
body=$(request "$url")
compose exec -T api python -c "from omnitrain.services import storage; storage.delete_file('theseus-models', 'smoke/check.txt')"
[ "$body" = "omnitrain smoke" ] || fail "a signed download through $OMNITRAIN_S3_DOMAIN failed: $body"
echo "ok  signed download through $OMNITRAIN_S3_DOMAIN"

headers=$(request -i -X OPTIONS -H "Origin: $APP" -H 'Access-Control-Request-Method: PUT' \
  "https://$OMNITRAIN_S3_DOMAIN/theseus-models/smoke/upload")
echo "$headers" | grep -qi "access-control-allow-origin: $APP" || fail "no CORS header for the app's origin"
echo "ok  CORS preflight for uploads"
echo "All checks passed."
