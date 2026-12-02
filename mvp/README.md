# Precision Intelligence: MVP

A construction-intelligence assistant for cost consultants and developers. Ask in plain language, for example:
- "If a US–Iran war pushes oil up 30%, what happens to P15's budget and what should we do?"
- "Has a steel spike like this happened before? What worked?"
- "Why is tower T3's 2BHK selling slowly?"

The **deterministic engines** (`../03_engine/pi_engine`) compute every number. An **LLM layer** (via OpenRouter) only routes the question to the right engines and writes the explanation. A **grounding check** rejects any number in an answer that no engine produced.

> All data is **synthetic**: a generated database shaped like a real cost-control system, with 15 projects and planted effects, so results can be checked against the truth. No client data is included.

## What it does

| Capability | Tool | Answers |
|---|---|---|
| Loss early-warning | `loss_outlook` | Forecast final cost by budget head (P10/P50/P90), where the loss comes from, and flags: commitment above budget, billing ahead of progress, heads with a high overrun history |
| Driver and scenario lab | `run_scenario` | Oil, war or steel-input shocks. Each material's pass-through is learned from purchase history. Outputs:<ul><li>cost impact by material and quarter;</li><li>forecast loss after the shock;</li><li>ranked levers (rate contract, forward-buy within storage limits, deferral, price on unsold flats), including which ones *not* to use.</li></ul> |
| Pattern memory | `find_similar_cases` | Has this happened before? Similar past episodes, how often they recurred, outcomes by action taken, and recorded takeaways. The search is validated leave-one-project-out |
| Sales intelligence | `sales_diagnosis` | A time-to-sale model on every flat: what facing, corner position, bedroom width, ventilation, view, floor and price do to booking speed. It splits a slow tower's gap into explained and unexplained parts, and recommends targeted pricing and a design brief |
| Delivery intelligence | `delivery_outlook` | P(handover on time), P50/P80 finish, the activities driving delay, slip ratios learned from completed projects, and recovery levers |
| Project memory | `search_memory` | Lessons distilled from past decisions as question-and-answer notes, in the style of MeMo, with provenance |
| Semantic layer | `/api/ontology/*` | A schema profile (keys, foreign-key candidates) and a draft glossary of concepts, metrics and mappings for a consultant to certify, in the style of Auto Ontology |

## Two modes

| Mode | When | How it answers |
|---|---|---|
| **AI** | `OPENROUTER_API_KEY` is set (`PI_LLM_PROVIDER=openrouter`) | The LLM picks tools (function calling), the engines compute, and the LLM writes the answer. The answer is checked by `grounding.py`: one repair round, then a visible "not grounded" warning |
| **Offline** | No key, or `PI_LLM_PROVIDER=offline` | A deterministic keyword router and template answers. Every answer is grounded by construction, and no AI is used |

## Run it

```bash
cd mvp
cp .env.example .env          # optional: add OPENROUTER_API_KEY for AI mode (never commit .env)
./run.sh                      # builds the demo DB if missing, serves http://127.0.0.1:8765
```

- **Command line:** `../03_engine/.venv/bin/python -m pi_mvp.cli ask "Where will P15 lose money?"`
- **Building the demo DB yourself:** `python -m pi_mvp.cli demo-db`
- **Python environment:** one with numpy, scipy, sqlalchemy, fastapi, uvicorn and httpx. `../03_engine/.venv` works.

## Configuration (`mvp/.env`)

| Variable | Default | Notes |
|---|---|---|
| `OPENROUTER_API_KEY` | — | Enables AI mode. It is sent only in the Authorization header, and never logged or shown |
| `PI_MODEL_MAIN` / `PI_MODEL_FAST` | `anthropic/claude-sonnet-5.5` / `anthropic/claude-haiku-5.5` | Any OpenRouter model with tool calling. Free models (`…:free`) need `data_collection=allow`, which the code permits **only with the synthetic demo database** |
| `PI_OR_DATA_COLLECTION` | `deny` | Asks OpenRouter to use only providers that do not collect data |
| `PI_DB_URL` | the demo SQLite | For a real system, use a **read-only** role on views without personal fields |

## Safety rules built in

- **Numbers come from engines.** The grounding check is unit-aware: ₹ crore/lakh, percentages and multipliers.
- **Combined figures are computed by tools.** For example, the forecast loss after a shock is a tool output, so the model never needs to do arithmetic.
- **Tool outputs are treated as data, not instructions.** This guards against prompt injection through stored text.
- **Only the question and aggregated tool outputs are sent to the model.** Row-level data, personal data and secrets are not.
- **The audit log (`var/llm_audit.jsonl`) holds metadata only:** model, tokens, latency and a request hash. No prompts, no keys.
- **The API binds to `127.0.0.1`.** Cross-site POSTs are refused, static file serving is traversal-safe, and the database is opened read-only.

## Tests

```bash
cd mvp && ../03_engine/.venv/bin/python -m pytest -q          # offline: no network, test double for the LLM
PI_RUN_LIVE=1 ../03_engine/.venv/bin/python -m pytest -q -m live   # one real OpenRouter call (needs a key)
```

The tests check that each engine finds the planted effects, the agent's tool loop and repair round, grounding edge cases, every API endpoint, and the integrations.

## Integrations (optional)

- [`integrations/auto_ontology`](integrations/auto_ontology/README.md): run NVIDIA Auto Ontology (Apache-2.0) against the demo data, with OpenRouter as its OpenAI-compatible model endpoint. Use synthetic or approved data only.
- [`integrations/memo`](integrations/memo/README.md): export the memory notes in the question-and-answer format MeMo (MIT) trains on, for a future GPU run. Training a MeMo memory model needs GPUs.

Fetch the reference repositories with `../scripts/pull_third_party.sh`.

## Where this goes next

- **Validate on real data.** Connect a read-only role on the real cost-control database, then re-run the engines' back-tests.
- **Use AI only where it earns its place.** The MVP logs which questions are asked and which tools answer them. Those become the fixed question catalogue for a fully deterministic, no-AI version. The offline mode already provides it.
