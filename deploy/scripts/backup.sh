#!/usr/bin/env bash
# Back up the database and the object store into a new timestamped folder: backup.sh <destination>
#
# The database is dumped FIRST. Objects are only ever added or removed together with their rows, so a store copied
# after the dump can hold an object the dump does not know (harmless), but not lose one the dump points at.
# .env is not copied: keep JWT_SECRET and OMNITRAIN_SECRETS_KEY somewhere safe yourself.
. "$(dirname "${BASH_SOURCE[0]}")/_lib.sh"

[ $# -eq 1 ] || { echo "usage: $0 <destination folder>" >&2; exit 2; }
OUT="$(mkdir -p "$1" && cd "$1" && pwd)/$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$OUT/objects"

echo "Dumping the database..."
compose exec -T postgres pg_dump -U omnitrain -d omnitrain --format=custom > "$OUT/database.dump"

for bucket in "${BUCKETS[@]}"; do
  echo "Copying bucket $bucket..."
  store_rclone "$OUT/objects" copy "store:$bucket" "/backup/$bucket"
done

echo "Backup written to $OUT"
