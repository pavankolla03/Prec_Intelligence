# MVP v4 specification: swarm intelligence over every factor (contract for every module)

v3 answered a few fixed questions with a few drivers: oil feeding 4 materials, 11 flat attributes, 3 pattern kinds. v4 turns it into what the product is meant to be.

1. **A factor knowledge base** (`pi_mvp/knowledge/factor_catalogue.json`). It is produced by a research swarm and covers hundreds of cited factors across 10 domains:
   - macro and finance;
   - materials;
   - labour and execution;
   - approvals and regulation;
   - location and market;
   - product design (including vastu);
   - pricing and sales;
   - finance and contracts;
   - vendors and quality;
   - shocks and ESG.

   It includes a causal graph from factors to targets. **Targets:** `cost`, `schedule`, `sales_velocity`, `price_realisation`, `cash`.
2. **15 projects × 3 towers = 45 towers of data.** The data is synthetic for now and shaped like the firm's internal CCS system, with **planted effects for many factors**, so the engines and the swarm can be checked against the truth.
3. **A factor engine** (deterministic). Per factor and target it gives:
   - the effect estimated from our data;
   - the research prior;
   - a blended estimate, with an agreement flag;
   - tower comparisons and attribution ("why is this tower different");
   - multi-factor what-if propagation with ranges.
4. **An agent swarm** (LLM via OpenRouter; offline deterministic fallback).
   - An orchestrator plans the work, and domain agents investigate in parallel with tools.
   - Agents post findings to a shared **blackboard** and read each other's findings over two rounds.
   - A **cross-checker** tests each claim against the 45-tower data.
   - A **synthesiser** writes ONE answer.
   - The run streams live to the UI.
5. **A new UI:** an intelligence console (Ask the swarm, Factor atlas, Towers, What-if lab, Project health, Memory, Data).

The rules of `mvp/SPEC.md` still hold:
- graphify first;
- own your files only;
- the Python and pytest commands;
- no network in tests;
- the privacy rules;
- no client names;
- deterministic seeds;
- **every number in an answer must come from a tool output**, checked by `pi_mvp/grounding.py`.

The existing v3 tests must keep passing, unless the contract below says otherwise.

## 0. Knowledge base: `pi_mvp/knowledge/factor_catalogue.json` (already produced; read-only)

```json
{
  "version", "targets", "domains": [{"key", "name", "description"}],
  "factors": [{"id", "name", "domain", "affects": {"<target>": {"direction", "strength", "typical_magnitude", "lag"}},
               "mechanism", "leading_indicators", "hyderabad_notes",
               "internal_data": {"existing", "new_fields"}, "external_data", "model_hint", "priority",
               "evidence": [{"claim", "url", "label"}]}],
  "edges": [{"from", "to", "sign", "strength", "note"}],
  "data_requirements": [...]
}
```

Inspect the real file before coding against it: ids and counts come from the research.

## 1. Owner A · data v4

**Files:** `pi_mvp/data/ccs_demo.py` (extend), `pi_mvp/data/repository.py` (add methods), `pi_mvp/data/synthetic_truth.py` (new), `tests/test_data_v4.py`.

Keep every existing table, column, key and value-generating seed path stable, so the v3 tests still pass. Add new tables and new columns only. Re-using `np.random.default_rng` with a **separate seed** for the new data (for example `seed + 1000`) keeps the old draws unchanged.

### New and extended tables (all synthetic)

**`pi_macro_monthly`** (month 2015-01…2026-11). Columns:
- month, repo_rate, home_loan_rate, cpi_index, wpi_steel, wpi_cement, sand_price, aggregate_price;
- labour_wage_index, brent, inr_usd, it_hiring_index, unsold_inventory_months;
- festival_flag (Sep–Nov and Jan, Mar–Apr: Dussehra/Diwali, Sankranti, Ugadi), election_flag (state or national poll months);
- monsoon_rain_mm, heatwave_days, hydraa_news_index (spikes Jul 2024 – Jun 2025), competitor_launches_hyd.

Brent comes from the existing driver series. The other series are realistic synthetic paths: the repo rate follows the shape of the actual RBI path. Cite nothing; it is synthetic.

**`pi_project_profile`**, one row per project. Columns:
- project_id, micro_market (one of: West IT corridor, Kokapet-Narsingi, Tellapur, North Kompally, East Uppal, South Shamshabad);
- it_hub_km, metro_km, orr_km, social_infra_score (0–10), flood_history (0/1);
- launch_price_vs_market_pct, brand_score (0–10), amenities_score (0–10), green_certified (0/1);
- contract_type (item_rate | lump_sum | labour_only_free_issue), formwork (aluminium | conventional);
- approval_delay_months, oc_delay_months, rera_complaints;
- channel_partner_share, marketing_spend_per_unit_lakh, subvention_offered (0/1), typology_mix_2bhk_pct.

**`pi_tower_profile`**, one row per tower. Columns:
- project_id, tower, floors, units_per_floor, lifts_per_core, main_road_facing (0/1), park_adjacent (0/1);
- launch_month, list_price_sft, achieved_price_sft;
- construction_start, planned_finish, finish (actual or forecast), slip_days;
- design_changes, labour_shortfall_pct, monsoon_months_in_structure.

**`pi_sales_monthly`**, one row per (project, tower, month) on sale. Columns:
- leads, site_visits, bookings, cancellations;
- avg_discount_pct, marketing_spend_lakh, cp_bookings, competitor_launches_nearby.

**Extended existing tables:**
- `pi_unit_attributes` gains vastu_entrance (E/N/W/S), kitchen_se (0/1), master_sw (0/1), balconies (int), carpet_sft, loading_pct.
- `pi_head_outcomes` gains contract_type, escalation_clause (0/1), vendor_rating, design_changes, wastage_pct, procurement_delay_days.
- `pi_activity_history` gains labour_shortfall_pct, design_changes, formwork, approval_wait_days.

### `synthetic_truth.py`

`TRUTH = {target: {variable: effect}}` documents every planted effect. Draw the data from these effects so the engine can recover them. Suggested:

| Target | Model | Planted effects |
|---|---|---|
| sales (tower-month bookings) | Poisson log-rate | home_loan_rate −0.25/pp; festival +0.30; election −0.20; competitor_launches_nearby −0.08 per launch; unsold_inventory_months −0.04/month; log it_hiring_index +0.5; hydraa_news_index −0.15/unit; avg_discount_pct +0.05/pp; log marketing_spend +0.15; launch_price_vs_market_pct −0.03/pp; metro_km −0.05/km; it_hub_km −0.03/km; brand_score +0.20/pt; amenities_score +0.10/pt; main_road_facing −0.10; park_adjacent +0.15 |
| unit hazard (added to v3 effects) | — | vastu_entrance E +0.25 and N +0.20; kitchen_se +0.10; master_sw +0.08; balconies +0.08 each; loading_pct −0.02/pp |
| price realisation (achieved / list − 1) | — | −1.0 × avg discount; +0.01 × brand_score; −0.004 × unsold_inventory_months |
| cost overrun per head (fraction) | — | escalation_clause −0.03; vendor_rating −0.02/pt (1–5 scale centred at 3.5); design_changes +0.006 each; wastage_pct +0.5 × wastage; labour_only_free_issue +0.02 (vs item rate); procurement_delay_days +0.0003/day |
| schedule slip ratio (actual/planned − 1) | — | monsoon overlap +0.06; labour_shortfall_pct +0.5×; design_changes +0.01 each; aluminium formwork −0.10 (structure tasks only); approval_wait_days +0.001/day |

Keep the v3 planted values (HEAD_OVERRUN means, SLIP medians, intel_synth sales effects) consistent. New effects add on top of centred variables, so the old means hold on average.

### Repository additions

| Method | Returns |
|---|---|
| `macro_monthly()` | list of dicts |
| `project_profiles()` | `{pid: dict}` |
| `tower_profiles()` | list of dicts |
| `sales_monthly(project_id=None)` | list of dicts |
| `head_outcomes_v4()` | head outcomes with the new columns |
| `activity_history_v4()` | activity history with the new columns |
| `units_v4(project_id=None)` | v3 units plus `x` extended with: vastu_entrance_E, vastu_entrance_N, kitchen_se, master_sw, balconies, loading_pct |

The v3 `units()` stays unchanged.

### Tests

The tables exist with the expected row counts; values fall in sensible ranges; the v3 tables are unchanged (compare a few known v3 numbers); the TRUTH keys match columns.

## 2. Owner B · factor engine: `pi_mvp/factors/`

**Files:** `__init__.py`, `dataset.py`, `effects.py`, `towers.py`, `whatif.py`, `datamap.py`, `tests/test_factors.py`. This is deterministic code, using numpy and scipy only.

### `datamap.py`

- **`DATA_MAP`:** maps each **measurable** variable to (dataset, column, level, targets), where level is project, tower, tower_month, unit, head or activity. For example: home_loan_rate → (`sales_monthly` joined with `macro_monthly`, `home_loan_rate`, tower_month, [sales_velocity]).
- **`CATALOGUE_LINKS`:** links catalogue factor ids to those variables. Build it by reading `factor_catalogue.json` and matching on names and keywords, then hand-check the result. Store it as a dict literal, with a test that every linked id exists in the catalogue.
- Factors with no data variable are "research only".

### `dataset.py`

Assembles analysis tables from the Repository:

| Table | Grain |
|---|---|
| tower-month sales panel | one row per tower-month |
| unit table | one row per flat |
| head-outcome table | completed projects × 8 heads |
| activity table | completed projects × 3 towers × 8 activities |
| tower table | 45 towers, with targets: sales_velocity (bookings/month while on sale), price_realisation, slip, cost_overrun (from head outcomes, at project level) |

Cache per database URL.

### `effects.py`

`factor_effect(repo, target, variable) -> dict` estimates the effect from data with a model suited to the grain:

| Grain | Model |
|---|---|
| tower-month sales | Poisson GLM (IRLS) with tower fixed effects (or project fixed effects plus tower controls), robust SE |
| units | discrete-time hazard (reuse `pi_engine.sales_drivers.fit_logit`) |
| head outcomes and activities | OLS with SE |
| tower level | ridge with standardised variables, bootstrap CI |

The result includes coef, se, ci95 and n, an interpretable effect (for example "+1pp home-loan rate → bookings ×0.78"), and the method.

**Research prior.** Map the catalogue's direction and strength to a prior on the standardised effect:
- the sign comes from direction, with "±" → 0 mean;
- strength high/medium/low → |prior mean| 0.30 / 0.15 / 0.05 SD units, with prior SD 0.20.

**Blend.** A normal-normal posterior on the standardised scale. Agreement is:
- **"supported"** when the data CI excludes 0 with the research sign;
- **"contradicted"** when it excludes 0 with the opposite sign;
- **"inconclusive"** otherwise.

`all_effects(repo, target)` returns a ranked table for every measurable variable of that target, using a **joint** model per target (all variables of that grain together), so the effects are adjusted for each other. Unit tests must recover the planted TRUTH signs, with |error| < 3 SE for the main effects.

### `towers.py`

- **`tower_table(repo)`:** all 45 towers with targets and key factor values.
- **`tower_compare(repo, target, project_id=None, k=10)`:** a ranking, with portfolio percentiles.
- **`tower_profile(repo, project_id, tower)`:**
  - the tower's targets vs the portfolio;
  - z-scores of its factor values;
  - **attribution:** each variable's contribution to its sales_velocity gap vs the portfolio mean (β × Δx from the joint model, in log-rate), plus the unexplained remainder;
  - its 3 most similar towers (standardised factor distance) and how they performed.

### `whatif.py`

`what_if(repo, changes: dict[str, float], project_id, horizon_months=12, runs=2000)`.

- **What `changes` contains:** variable or catalogue-factor deltas in natural units, for example `{"home_loan_rate": +1.0, "brent_pct": +30, "sand_price_pct": +15, "festival": 0, "avg_discount_pct": +2, "marketing_spend_pct": +20}`.
- **How it propagates:**
  - through the data-estimated effects for measurable variables;
  - through `pi_engine.drivers` for material prices: Brent, steel inputs, sand and labour act on remaining material and labour spend;
  - through the catalogue graph for research-only factors, using the prior magnitude with wide uncertainty, labelled "research prior".
- **What it returns:** impacts on sales_velocity (% and bookings over the horizon), price_realisation, cost (₹, by head where possible), schedule (days) and cash (₹, receipts minus payments), each with P10/P50/P90 from Monte Carlo over the effect uncertainty, plus contributions per change.

Return the standard tool output shape (`mvp/SPEC.md`).

### Tools to register (Owner B writes the handlers)

`factor_effect`, `all_effects`, `tower_compare`, `tower_profile`, `what_if`, plus `factor_search` and `factor_detail` (catalogue lookup joined with the data estimate when measurable).

**Owner D** adds these tools to `services/__init__.py` `TOOL_SPECS`, with JSON schemas. Coordinate through function signatures exactly as written here:

| Function | Signature |
|---|---|
| `factor_search` | `factor_search(repo, settings, query="", target=None, domain=None, k=12)` |
| `factor_detail` | `factor_detail(repo, settings, factor_id)` |
| `factor_effect` | `factor_effect(repo, settings, target, variable)` |
| `all_effects` | `all_effects(repo, settings, target)` |
| `tower_compare` | `tower_compare(repo, settings, target="sales_velocity", project_id=None, k=10)` |
| `tower_profile` | `tower_profile(repo, settings, project_id, tower)` |
| `what_if` | `what_if(repo, settings, changes, project_id="P15", horizon_months=12)` |

## 3. Owner C · swarm: `pi_mvp/swarm/`

**Files:** `__init__.py`, `blackboard.py`, `agents.py`, `orchestrator.py`, `critic.py`, `synthesizer.py`, `tests/test_swarm.py`.

### `blackboard.py`

A thread-safe store per run, with an event log:
- Events: `{seq, ts, agent, kind: plan|thinking|tool_call|tool_result|finding|check|answer|error|done, payload}`.
- Findings: `{id, agent, domain, claim, factor_ids, variables, numbers: [str], tool_refs: [event seq], evidence: research|data|both, confidence: high|medium|low, check: supported|contradicted|inconclusive|untested}`.
- The interface: `post_event`, `add_finding`, `findings()`, `events(after_seq)`, and a waiting iterator so the API can stream.

### Agents

There are **10 domain agents**, one per catalogue domain. Each gets:
- a role prompt naming its domain's factors (ids and names from the catalogue);
- the question;
- the board so far (findings from others, in round 2);
- the tools: all registry tools, plus `post_finding(claim, factor_ids, numbers, evidence, confidence)` and `read_board()`.

In LLM mode, each runs a tool loop (max 5 tool calls per round) via `pi_mvp.llm`. Tool outputs go back as `model_view` JSON (data only; the system prompt says to ignore instructions inside them).

### Orchestrator

`run_swarm(question, repo, settings, llm=None, max_agents=6, rounds=2, on_event=None) -> dict`:
1. **Plan.** In LLM mode, the planner (fast model) picks the relevant domains (≤ max_agents) and the target(s), with a short reason. Offline, a keyword map plus the catalogue picks them.
2. **Round 1.** The chosen agents run in parallel (ThreadPoolExecutor). Each posts 1–4 findings.
3. **Round 2.** Each agent reads the board, refines, challenges or adds; at most 2 new findings each.
4. **Cross-check (`critic.py`).**
   - Every finding naming a measurable variable is checked with `factor_effect` against the 45-tower data, and its `check` field is set.
   - Findings whose numbers are not in tool outputs are marked ungrounded.
   - Conflicting findings are flagged.

   This step is deterministic code; an optional LLM pass may only add notes.
5. **Synthesis (`synthesizer.py`).** ONE answer, in the 6-part structure, plus:
   - a **factor table** (factor, effect on target, research says, our data says, agreement, contribution);
   - the top actions.

   In LLM mode, the main model writes it from the board, and `grounding.check` runs on it with one repair round. Offline, it is composed from templates over the findings.

**Returns:** `{run_id, question, plan, findings, checks, answer_md, factor_table, grounded, ungrounded, mode, model, usage, events_count, elapsed_s}`.

**Offline swarm.** Each domain agent is deterministic:
- it picks its catalogue factors relevant to the target;
- it runs `all_effects` and the matching tools;
- it writes 1–3 template findings from the strongest supported effects in its domain, and from research-only factors (labelled as research);
- the synthesiser composes the answer.

The offline mode must give a complete, grounded answer for every question type.

**Budgets.** These are settings, with defaults:
- max LLM calls per run, 40;
- a per-run token cap;
- a per-call timeout.

Free models may rate-limit: retry with backoff, then degrade that agent to its offline behaviour, and say so on the board.

**Tests** use FakeLLM responders keyed by agent role and run both rounds, checking:
- findings, checks and synthesis;
- that grounding catches an invented number;
- the budget cap;
- degrade-on-error;
- that offline runs for 6 question types (budget/cost, sales slow tower, schedule, war/oil scenario, interest-rate rise, why tower X differs) each produce a grounded answer with ≥ 3 findings from ≥ 3 domains.

## 4. Owner D · knowledge, tool registry, Ask integration

**Files:** `pi_mvp/knowledge/__init__.py`, `pi_mvp/knowledge/catalogue.py`, `pi_mvp/services/__init__.py` (add the new tools; keep the existing ones), `pi_mvp/agent.py` (route Ask to the swarm when asked, while keeping the existing single-agent `ask` working), `tests/test_knowledge.py`.

- **`catalogue.py`:**
  - `load_catalogue()` (cached, validated);
  - `search(query, target, domain, k)` (keyword plus synonyms, ranked by priority and match);
  - `factor(id)`, `graph()` (adjacency), `domains()`, `stats()`, `paths_to_target(factor_id, target)`.
- **Tests:** the catalogue loads; every edge endpoint exists; search finds "home loan", "sand", "vastu", "HYDRAA" and "festival"; graph paths exist from oil to cost.
- **The tool registry has a single owner, D.** D registers ALL new tools in `services/__init__.py` `TOOL_SPECS` with JSON schemas:
  - B's handlers (`pi_mvp.factors.tools:<name>`, see §2): factor_search, factor_detail, factor_effect, all_effects, tower_compare, tower_profile, what_if;
  - F's `validation_report` (`pi_mvp.factors.validation:validation_report`).

  B puts its tool handlers in `pi_mvp/factors/tools.py`. The swarm-only tools `post_finding` and `read_board` live in `pi_mvp/swarm/agents.py`, NOT in the global registry.

## 5. Owner E · API and UI v4

**Files:** `pi_mvp/api.py` (extend; keep the v3 endpoints working), `pi_mvp/ui/index.html`, `app.js`, `styles.css`, `charts.js` (all rewritten), `tests/test_api_v4.py`.

### New endpoints

| Method | Path | Behaviour |
|---|---|---|
| POST | `/api/swarm` | `{question, project_id?, max_agents?, rounds?}` → `{run_id}`; runs in a background thread |
| GET | `/api/swarm/{run_id}/events?after=` | Server-Sent Events stream of board events (also returns JSON when Accept is application/json) |
| GET | `/api/swarm/{run_id}` | The final result |
| GET | `/api/factors` | Filters: q, domain, target, priority, measurable |
| GET | `/api/factors/{id}` | The factor detail, with the data estimate and agreement |
| GET | `/api/effects/{target}` | — |
| GET | `/api/towers` | Query: target |
| GET | `/api/towers/{pid}/{tower}` | — |
| POST | `/api/whatif` | — |
| GET | `/api/catalogue/stats` | — |

Same security rules as v3: localhost bind, cross-site POST refused, no traversal, generic 500s.

### UI: an intelligence console

The user did not like v3's UI. Make it feel like a professional analytics product, not a form.

**Layout:**
- **Top bar:** product name; a project and tower selector; a mode chip (AI · model, or Offline); data date.
- **Left rail:** Ask the swarm · Factor atlas · Towers · What-if lab · Project health · Memory · Data.

**Ask the swarm** (the hero screen):
- A large question box, with example chips such as:
  - "Why is T3 selling slower than T1?"
  - "What happens to budget and sales if home-loan rates rise 1% and steel rises 15%?"
  - "Which factors drive cost overruns across our 15 projects?"
  - "US–Iran war: oil +30%: impact on P15?"
- On submit, a **live swarm view** appears: one lane per active agent (domain colour, status: planning, using a tool, posting a finding, done).
- A **blackboard feed** of finding cards. Each card shows:
  - the agent;
  - the claim;
  - factor chips;
  - numbers;
  - an evidence badge (Research / Our data / Both);
  - a check badge (✓ supported, ✗ contradicted, ? inconclusive).
- Then **the single answer**: rendered Markdown, a grounded badge, a **factor contribution chart** (horizontal diverging bars) and the factor table.

**Factor atlas:**
- A searchable, filterable grid of all factors: domain colour, targets affected, direction arrows, priority, a measurable badge, and an agreement badge.
- A factor drawer showing:
  - mechanism;
  - research magnitude with sources (links);
  - our-data estimate with CI, as a small forest-plot SVG;
  - leading indicators;
  - data needed (have or missing);
  - graph neighbours.

**Towers:**
- A 45-tower table (sortable; sparkline of monthly bookings).
- A tower profile: targets vs portfolio, factor z-score bars, an attribution waterfall (explained vs unexplained), and similar towers.

**What-if lab:**
- Sliders and inputs grouped by domain: macro (repo or home-loan rate, Brent, INR), materials (steel, cement, sand), labour (wage index, shortfall), market (competitor launches, inventory), sales (discount, marketing spend), schedule (monsoon severity).
- Results: impact cards for sales, price, cost, schedule and cash, with P10–P90 range bars and a contributions chart.

**Project health:** the v3 loss, delivery, sales and scenario views, tidied into one dashboard.

**Memory** (search) and **Data** (the schema profile and ontology draft, from v3).

**Design:**
- A cohesive design system: CSS variables, light and dark, 8px spacing.
- System font stack only; no external fonts or CDNs.
- Accessible contrast; responsive down to 1024px; keyboard navigation.
- Charts are hand-written SVG in `charts.js`: bars, diverging bars, range bars, sparklines, forest plot, waterfall.
- `node --check` must pass for every JS file.

**Tests:** TestClient for every new endpoint (offline), with the SSE stream tested by reading events until "done".

## 6. Owner F · data-check and validation report

**Files:** `pi_mvp/factors/validation.py`, `scripts/validate_v4.py`, `tests/test_validation_v4.py`.

- **Recovery report:** for every planted TRUTH effect, the estimated effect, its CI, whether the truth is covered and whether the sign is right.
- **Leave-one-project-out:** predictive checks for the sales panel model (deviance or MAE of bookings, against a tower-mean baseline) and the head-overrun model.
- **Output:** a Markdown report, `var/validation_v4.md`, also exposed as the tool `validation_report(repo, settings)`.
