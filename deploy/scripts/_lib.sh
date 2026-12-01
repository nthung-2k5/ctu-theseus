# Shared by backup.sh and restore.sh: the compose project, its .env, and an object-store copy through rclone.
set -euo pipefail
DEPLOY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_FILE="$DEPLOY_DIR/.env"
[ -f "$ENV_FILE" ] || { echo "No $ENV_FILE: this must run on the deployment host." >&2; exit 1; }
# Read .env as Compose does, as KEY=VALUE lines: running it as shell code would execute part of a value with a space
# in it ("tls internal") or a `$`.
while IFS= read -r line || [ -n "$line" ]; do
  line="${line%$'\r'}"
  [[ "$line" =~ ^[A-Za-z_][A-Za-z0-9_]*= ]] || continue
  value="${line#*=}"
  if [[ "$value" =~ ^\"(.*)\"$ || "$value" =~ ^'(.*)'$ ]]; then value="${BASH_REMATCH[1]}"; fi
  export "${line%%=*}=$value"
done < "$ENV_FILE"

BUCKETS=(theseus-datasets theseus-training theseus-models)
RCLONE_IMAGE="rclone/rclone:1.71.2"

compose() {
  docker compose -f "$DEPLOY_DIR/docker-compose.prod.yml" --env-file "$ENV_FILE" "$@"
}

# rclone on the compose network, with the deployment's store as the remote "store:" and a local folder at /backup.
store_rclone() {
  local folder="$1"
  shift
  # Under Git Bash on Windows, hand docker a Windows path and leave the paths inside the container alone.
  if command -v cygpath > /dev/null; then folder="$(cygpath -m "$folder")"; fi
  MSYS_NO_PATHCONV=1 docker run --rm --network omnitrain_default -v "$folder:/backup" \
    -e RCLONE_CONFIG_STORE_TYPE=s3 \
    -e RCLONE_CONFIG_STORE_PROVIDER=Other \
    -e RCLONE_CONFIG_STORE_ENDPOINT=http://rustfs:9000 \
    -e RCLONE_CONFIG_STORE_ACCESS_KEY_ID="$S3_ACCESS_KEY" \
    -e RCLONE_CONFIG_STORE_SECRET_ACCESS_KEY="$S3_SECRET_KEY" \
    "$RCLONE_IMAGE" "$@"
}
