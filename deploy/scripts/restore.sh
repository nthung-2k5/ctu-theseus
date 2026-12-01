#!/usr/bin/env bash
# Restore a backup made by backup.sh: restore.sh <backup folder> [--yes]
#
# REPLACES the database with the dump and copies the objects back. Objects that are in the store but not in the backup
# are left alone (they are orphans of the restored database, not part of it). The API is stopped meanwhile.
. "$(dirname "${BASH_SOURCE[0]}")/_lib.sh"

[ $# -ge 1 ] || { echo "usage: $0 <backup folder> [--yes]" >&2; exit 2; }
BACKUP="$(cd "$1" && pwd)"
[ -f "$BACKUP/database.dump" ] && [ -d "$BACKUP/objects" ] || { echo "$BACKUP is not a backup folder." >&2; exit 1; }
if [ "${2:-}" != "--yes" ]; then
  read -r -p "This replaces the database of the running deployment with $BACKUP. Type 'restore' to go on: " answer
  [ "$answer" = "restore" ] || { echo "Nothing changed."; exit 1; }
fi

compose up -d postgres rustfs
compose stop api web

for bucket in "${BUCKETS[@]}"; do
  echo "Copying bucket $bucket back..."
  store_rclone "$BACKUP/objects" mkdir "store:$bucket"
  [ -d "$BACKUP/objects/$bucket" ] && store_rclone "$BACKUP/objects" copy "/backup/$bucket" "store:$bucket"
done

echo "Restoring the database..."
compose exec -T postgres pg_restore -U omnitrain -d omnitrain --clean --if-exists --no-owner --exit-on-error \
  < "$BACKUP/database.dump"

# The API applies any newer migrations when it starts.
compose up -d
echo "Restored from $BACKUP"
