#!/usr/bin/env bash
# PostgreSQL round-trip test for the canonical data model.
#   throwaway cluster -> schema -> load synthetic data + engine outputs -> checks -> teardown
# Usage:  scripts/pg_roundtrip_test.sh      (needs initdb, pg_ctl, psql on PATH; run demo.py first)
# Env:    PI_PG_TMP=/some/dir (working dir, default mktemp)   PI_PG_PORT=55432
set -euo pipefail
export LC_ALL=C LANG=C        # macOS: postmaster refuses to start without a valid locale
HERE="$(cd "$(dirname "$0")/.." && pwd)"
WORK="${PI_PG_TMP:-$(mktemp -d)}"
PORT="${PI_PG_PORT:-55432}"
DATA="$HERE/data/synthetic"
OUT="$HERE/out/db"
mkdir -p "$WORK"
cleanup() { pg_ctl -D "$WORK/pgdata" -m fast stop >/dev/null 2>&1 || true; rm -rf "$WORK/pgdata"; }
trap cleanup EXIT
rm -rf "$WORK/pgdata"
initdb -D "$WORK/pgdata" -U pi_owner --auth=trust -E UTF8 >/dev/null
pg_ctl -D "$WORK/pgdata" -o "-p $PORT -c listen_addresses=127.0.0.1 -c unix_socket_directories=''" -l "$WORK/pg.log" -w start >/dev/null
PSQL=(psql -X -q -v ON_ERROR_STOP=1 -h 127.0.0.1 -p "$PORT" -U pi_owner)
"${PSQL[@]}" -d postgres -c "CREATE DATABASE pi_test"
"${PSQL[@]}" -d pi_test -f "$HERE/sql/schema_postgres.sql"
echo "schema applied: $("${PSQL[@]}" -d pi_test -At -c "SELECT count(*) FROM information_schema.tables WHERE table_schema IN ('core','ref','src','proj','snap','rules','audit') AND table_type='BASE TABLE'") tables"
load() {
  local file="$1" table cols
  table="$(basename "$file" .csv)"
  cols="$(head -1 "$file")"
  "${PSQL[@]}" -d pi_test -c "\\copy $table($cols) FROM '$file' WITH (FORMAT csv, HEADER true)"
  printf '  loaded %6d rows into %s\n' "$("${PSQL[@]}" -d pi_test -At -c "SELECT count(*) FROM $table")" "$table"
}
for t in core.organization ref.uom ref.uom_alias ref.material_class ref.material core.party ref.cost_code \
         ref.activity_type ref.norm_set ref.consumption_norm ref.price_index proj.project proj.budget_version \
         proj.budget_line proj.budget_phasing proj.boq_item proj.cost_txn proj.progress_measurement proj.material_txn \
         proj.schedule_version proj.schedule_activity proj.activity_dependency snap.project_outcome; do
  load "$DATA/$t.csv"
done
for t in snap.project_snapshot snap.cost_code_snapshot snap.model_version snap.forecast rules.rule_definition rules.rule_evaluation; do
  load "$OUT/$t.csv"
done
"${PSQL[@]}" -d pi_test -f "$HERE/sql/checks.sql"
echo "PostgreSQL round-trip test: OK"
