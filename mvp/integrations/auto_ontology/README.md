# NVIDIA Auto Ontology on the demo data (optional)

[Auto Ontology](../../../third_party/auto-ontology) (NVIDIA, Apache-2.0) reads a database schema plus sampled values and
uses an LLM to draft an **ontology / semantic layer** (business terms, relationships, SQL attributes), then answers
questions with text-to-SQL. Here we use it to *draft* the semantic layer for our demo data, using **OpenRouter** as the
model endpoint. It is an optional side tool: the MVP runs without it.

Fetch the source first: `scripts/pull_third_party.sh` (puts it in `third_party/auto-ontology`).

## Files

| File | Purpose |
|---|---|
| `load_demo_to_postgres.py` | Copies the demo SQLite tables (16 tables, 13,348 rows) into Postgres. Direct load with `--url` (SQLAlchemy plus a driver such as `psycopg`), else writes a SQL+CSV bundle to `generated/`. |
| `compose.demo-db.yml` | Postgres 17 that loads that bundle on first start. Published on `127.0.0.1:5433`, database `ccs_demo`, user `demo`. |
| `env.openrouter.template` | The Auto Ontology `.env` lines that point its model roles at OpenRouter. Placeholders only. |

## What runs where

| Piece | Runs | Notes |
|---|---|---|
| Demo Postgres (`pi-demo-db`) | Your machine, Docker | Synthetic data only. |
| Auto Ontology stack (Postgres+pgvector, Neo4j, backend, ingestion, web app on :3000, MCP :3003) | Your machine, Docker | Long first build; needs a key. |
| Model calls (reasoning, extraction, embeddings) | **OpenRouter**, then the model provider | This is where data leaves the machine. |

## Step by step

```bash
# 1. Demo data as Postgres (from mvp/)
python -m pi_mvp.cli demo-db                                   # builds var/ccs_demo.db if missing
python integrations/auto_ontology/load_demo_to_postgres.py     # writes integrations/auto_ontology/generated/
export DEMO_DB_PASSWORD='<choose one>'
docker compose -f integrations/auto_ontology/compose.demo-db.yml up -d --wait
docker exec pi-demo-db psql -U demo -d ccs_demo -c "select count(*) from sales_units"   # expect 5760

# 2. Auto Ontology configuration
cd ../../third_party/auto-ontology            # from the project root
cp .env.example .env
# open .env and replace the matching lines with those in mvp/integrations/auto_ontology/env.openrouter.template
# (fill the OpenRouter key, the embedding model, new passwords, AUTH_SECRET).

# 3. Start the stack (needs the OpenRouter key; first build is long)
docker compose up -d --build
# 4. Open http://localhost:3000, sign in with the admin user from .env,
#    Settings -> Semantic Compilation -> on. Ingestion reads CONNECTION_STRINGS (the demo DB).
```

Stop and clean up: `docker compose down -v` in each folder (`-v` deletes the data volumes).
If you only want the data file, no Docker: `python integrations/auto_ontology/load_demo_to_postgres.py --url postgresql+psycopg://...` after `pip install 'psycopg[binary]'`.

The bundle is generated, so it is git-ignored. The initdb scripts run only when the data volume is empty; after
regenerating the bundle, run `docker compose -f ... down -v` first.

### Model-role mapping

Variable names are those of Auto Ontology's `.env.example`: each role has `<ROLE>_ENDPOINT`, `<ROLE>_API_KEY`, `<ROLE>_MODEL`.

| Role | Used for | OpenRouter setting |
|---|---|---|
| `REASONING` | answering agent, ontology build, PII detection | `anthropic/claude-sonnet-5.5` |
| `NON_REASONING` | quick extraction and rewriting | `anthropic/claude-haiku-5.5` |
| `EMBED` | pgvector index of tables, columns, terms | an embedding model id from OpenRouter (you choose; see the template note) |
| `RERANK` | picks owner term for bridge-table attributes (compile time only) | no OpenRouter equivalent: self-host, or skip (template explains) |

## What data leaves the machine

With this setup, Auto Ontology sends to the model endpoint (OpenRouter, then the model vendor):

- **schema**: table and column names, types, keys;
- **sampled values**: distinct values and example rows from columns, used to describe columns and verify joins;
- **your chat questions** and the SQL results used to compose answers;
- **text to embed**: descriptions of tables, columns and terms.

It does not need your whole table, but sampled values are real values. So: **use synthetic or explicitly approved data
only.** Do not point it at a live client database through a hosted endpoint. For real data use a self-hosted OpenAI-compatible
endpoint (set `*_ENDPOINT` to it) so nothing leaves your network. Keep `KUMO_RFM_API_KEY` unset (KumoRFM would upload table rows to a hosted service),
and optionally set `PREVENT_SEMANTIC_FK_DB_QUERIES=true` to send fewer sampled values.
Never commit `.env`; the template contains placeholders only. Compose publishes every service port on the host: run it on a trusted machine and change all default passwords.

## Licences

- NVIDIA Auto Ontology: Apache-2.0 (see its `LICENSE` and `THIRD_PARTY_NOTICES.md`; the container image has its own notices).
- This folder (loader, compose, template): same terms as this repository. The Postgres image is under the PostgreSQL licence.
- Model use via OpenRouter is subject to OpenRouter's and each model vendor's terms.

## How this maps to our deterministic design

Our product answers numbers from **deterministic engines** over a **certified semantic layer**: every term maps to a known
table and column, and an LLM only routes questions and words the answer. Auto Ontology is a **drafting aid** for that layer,
the same job as `pi_mvp/ontology.py` (`profile_schema`, `draft_semantic_layer`).

- Its output is a *draft*. A person reviews it, corrects the terms and metric definitions, and only then marks it
  certified (`"certification": "pending"` in our draft JSON). Nothing from the draft is used as truth before that.
- We do **not** use its text-to-SQL for product answers: numbers there come from our engines, not from generated SQL.
- Compare its draft with ours (`GET /api/ontology/draft`) to find missed terms and wrong joins.

The other integration, `integrations/memo/`, covers the *statistical memory* side.
