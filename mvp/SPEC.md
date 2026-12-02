# MVP build specification (contract for every module)

The MVP puts the deterministic engines (`03_engine/pi_engine`) behind an API and a web UI. An **LLM layer** (OpenRouter) handles language only:
- routing questions to tools;
- parsing scenarios written in plain language;
- writing explanations;
- distilling memory notes;
- drafting the ontology.

**The LLM never computes or invents a number.** Every number in an answer must come from a tool output; `pi_mvp/grounding.py` enforces this. With no API key, the app runs **offline**: a deterministic keyword router plus template answers. The same tools answer in both modes.

All data is synthetic (`pi_mvp/data/ccs_demo.py`). Projects P01–P14 are completed; **P15 is live**, with data date 2026-11-01. The target handover is 2027-12-31.

## Ground rules for every module author

- **Use graphify first.** `graphify-out/graph.json` exists at the project root. Before reading raw source files, run `cd /Users/pavankolla/Desktop/PrecesionConsulting_KnowledgeEngine && graphify query "<question>"` (or `graphify explain "<concept>"`) to orient yourself. Read raw files only after that, or to modify or debug specific lines.
- **Python:** use `/Users/pavankolla/Desktop/PrecesionConsulting_KnowledgeEngine/03_engine/.venv/bin/python`. It has numpy, scipy, sqlalchemy, fastapi, uvicorn, httpx and pytest. Do not install packages without a strong reason. If you must, use `uv pip install --python <that python> <pkg>`, and list the package in `mvp/pyproject.toml`.
- **Running tests:** `cd mvp && ../03_engine/.venv/bin/python -m pytest -q tests/<your test file>`. Tests must not touch the network. Live LLM tests are `@pytest.mark.live`, and skip unless `live_key()` from `mvp/tests/conftest.py` returns a key. Import it as `from conftest import live_key` (the package name `tests` resolves to `03_engine/tests`, which `pi_mvp` puts on `sys.path`).
- **Do not edit files you do not own** (see the ownership table). If you need a change in someone else's file, say so in your final report.
- **Deterministic:** fixed seeds everywhere, so tests are reproducible.
- **Privacy:** never send raw rows, unit-level personal data or secrets to the LLM. Send only the user's question, tool definitions and tool outputs (aggregates). Never log prompts or keys; `pi_mvp/llm.py` already audits metadata only.
- **No client names.** Never mention any real company or client.

## Shared modules (already written; do not change their interfaces)

### `pi_mvp/config.py`: `Settings`

`Settings.from_env(**overrides)` has these fields:
- `db_url`
- `llm_provider` (`"offline"` | `"openrouter"` | `"fake"`)
- `openrouter_api_key`
- `model_main` (`anthropic/claude-sonnet-5.5`)
- `model_fast` (`anthropic/claude-haiku-5.5`)
- `max_tool_rounds`
- `request_timeout`
- `max_output_tokens`
- `var_dir`

`settings.public()` returns a version that is safe to show.

### `pi_mvp/llm.py`

- `LLMResponse(content, tool_calls: list[ToolCall], model, usage)`
- `ToolCall(id, name, arguments: dict)`
- `OpenRouterClient(api_key, model, timeout, max_tokens, audit_path).chat(messages, tools=None, model=None, json_mode=False, temperature=0.0, max_tokens=None) -> LLMResponse`
- `FakeLLM(script=[LLMResponse...] | responder=fn(messages, tools))` has the same `.chat` and records `.calls`.
- `assistant_message(resp)` and `tool_message(call_id, content)` build the conversation turns in OpenAI format.
- `make_llm(settings, fast=False)` returns the client, or `None` in offline mode.

### `pi_mvp/data/repository.py`: `Repository(db_url)` (read-only)

| Method | Returns |
|---|---|
| `projects()` | List of dicts: id, name, status, start_date, end_date, budget, data_date, target_handover, launch_date, sales_obs_months |
| `project(id)` | One of those dicts |
| `live_project_ids()` | `['P15']` |
| `budget_lines(pid)` | head, location, budget, version |
| `work_orders(pid)` | wo_id, head, location, vendor_id, vendor, vendor_rating, value, date |
| `bills(pid)` | bill_id, wo_id, head, date, gross, retention, status |
| `head_outcomes()` | project_id, head, budget, final_cost (completed projects P01–P14) |
| `schedule(pid)` | task_id, name, head, tower, start_date, end_date, duration, opt_duration, pes_duration, actual_pct, predecessors (list of `{task, lag}`) |
| `progress_by_head(pid)` | `{(head, tower): pct}` |
| `activity_history()` | project_id, activity_type (FND, S1, S2, S3, MAS, MEP, LIFT, FIN), tower, planned_days, actual_days, monsoon_overlap |
| `driver_index()` | `{"months": [...], "brent": [...], "steel_raw": [...], "cement_dem": [...]}` (2015-01 to 2026-11) |
| `purchase_rates()` | `{"months": [...], "steel": [...], "cement": [...], "bitumen": [...], "diesel": [...]}` (₹ per MT, bag, MT, litre) |
| `material_plan(pid)` | `{"months": [...], "qty": {mat: [...]}, "fixed": {mat: [...]}, "current_rate": {mat: rate}, "uom": {mat: uom}}` |
| `units(pid=None)` | Units in the `pi_engine.sales_drivers` shape: id, project, tower, floor, unit, typology, facing, price, area_sft, x{facing_E, facing_N, facing_W, corner, bedroom_width, cross_vent, view_park, view_road, floor_low, rel_price, is_3bhk}, sold_month, months_observed |
| `cases()` | id, project, month, kind, action, outcome, unit, takeaway, features (the `pi_engine.cases` shape) |
| `decision_log(pid=None)` | id, project_id, month, kind, decision, owner, outcome_text |
| `table_names` | List of table names |

### Other shared modules

- **`pi_mvp/fmt.py`:** `inr(x)` returns "₹1.22 Cr", "₹121.9 L" or "₹4,500". `pct(x)` turns 0.052 into "5.2%". `table(title, columns, rows)`.
- **`pi_mvp/services/__init__.py`:**
  - `TOOL_SPECS` is the registry of 7 tools with names, handlers and JSON-schema parameters.
  - `openai_tools()` and `call_tool(repo, settings, name, args)`.
  - Handler signature: `handler(repo, settings, **arguments) -> dict`.
  - Output shape: `{"tool", "project_id", "headline", "summary": [str], "tables": [table], "data": {}, "evidence": [str], "caveats": [str]}`.
  - Money appears as raw rupees in `data` and as formatted strings (`fmt.inr`) in `headline`, `summary` and `tables`.
  - Percentages are fractions in `data` and formatted with `fmt.pct` in text.
- **`tests/conftest.py`:** session fixtures `demo_db`, `settings` (offline, temp var_dir) and `repo`; also `live_key()`.

## Engines to reuse (in `03_engine/pi_engine`)

| Module | What to use |
|---|---|
| `drivers` | `estimate`, `shock_path`, `response`, `scenario`, `simulate`, `lever_forward_buy`, `lever_rate_lock`, `lever_defer`, `price_rise_to_recover` (see `demo_v03.py` for exact usage) |
| `cases` | `CaseBase`, `lopo_validation`; profiles in `intel_synth.SITUATION_PROFILES`; features in `intel_synth.CASE_FEATURES` |
| `sales_drivers` | `fit`, `explain_gap`, `lopo`, `FEATURES`, `LABELS` |
| `memory` | `Moments`, `Counts`, `Memory`, `log_delays`, `delay_quantile` |
| `cpm` | `Activity`, `cpm` |

`bayes`, `reference_class` and `montecarlo` are optional.

## Module ownership (each agent writes ONLY its own files)

| Owner | Files | Must provide |
|---|---|---|
| A · cost and delivery | `pi_mvp/services/portfolio.py`, `pi_mvp/services/loss.py`, `pi_mvp/services/delivery.py`, `tests/test_services_cost_delivery.py` | `list_projects`, `loss_outlook`, `delivery_outlook` |
| B · drivers, cases, sales | `pi_mvp/services/scenario.py`, `pi_mvp/services/cases.py`, `pi_mvp/services/sales.py`, `tests/test_services_drivers_cases_sales.py` | `run_scenario`, `find_similar_cases`, `sales_diagnosis` |
| C · agent | `pi_mvp/grounding.py`, `pi_mvp/agent.py`, `tests/test_grounding.py`, `tests/test_agent.py` | `ask()`, offline router, grounding |
| D · language, memory, ontology | `pi_mvp/scenario_parser.py`, `pi_mvp/memory_notes.py`, `pi_mvp/ontology.py`, `tests/test_scenario_parser.py`, `tests/test_memory_notes.py`, `tests/test_ontology.py` | `parse_scenario`, `build_memory`, `search_memory` (tool handler), `profile_schema`, `draft_semantic_layer` |
| E · API and UI | `pi_mvp/api.py`, `pi_mvp/ui/*`, `pi_mvp/cli.py`, `run.sh`, `tests/test_api.py` | FastAPI app, web UI, CLI |
| F · integrations | `integrations/auto_ontology/*`, `integrations/memo/*` | Auto Ontology sidecar via OpenRouter; MeMo data export |

## Behaviour required from each module

### A · `loss_outlook(repo, settings, project_id)`

- **Per head** (FND, STR, MAS, MEP, FIN, LIFT, EXT, PRE): budget (sum of `budget_lines`), committed (WO value), billed (gross bills), physical % (`progress_by_head`, duration-weighted per head across towers), and EAC.
- **EAC** = billed + remaining committed work × (1 + expected overrun) + unawarded budget × (1 + expected overrun).
  - Remaining committed work = committed − billed, floored at 0. Over-billing (billed above physical % × WO value) is flagged, not counted as progress.
  - Unawarded budget = budget − committed, floored at 0.
- **Expected overrun per head** comes from `head_outcomes()` via `pi_engine.memory`:
  - Moments of final/budget − 1 give the mean and predictive P10/P90;
  - Counts give the share of projects whose head overran by more than 5%, with a beta interval.
- **Project totals:** EAC P10/P50/P90 (sum of per-head quantiles, or a simple Monte Carlo), forecast loss = EAC − budget, and P(loss > 0).
- **Flags:**
  - WO committed above budget for that head/location;
  - over-billing vs physical progress (billed − physical % × WO value > 2% of WO value);
  - heads with a high historical overrun rate.
- `headline` and `summary` cite the top 3 heads by forecast loss.

### A · `delivery_outlook(repo, settings, project_id, runs=2000)`

- **Durations:** for unfinished tasks, use the remaining share of the duration, sampled from a triangular distribution (opt_duration, duration × the learned slip ratio for that activity type from `activity_history`, pes_duration). Finished tasks are fixed.
- **Simulation:** run CPM (`pi_engine.cpm`) per run on the predecessor network, from the data date, to get the finish date distribution.
- **Outputs:**
  - P50 and P80 finish dates;
  - P(finish ≤ target_handover);
  - criticality index per task (the share of runs in which the task is critical);
  - top 5 delay drivers;
  - learned slip ratios per activity type (a median, with monsoon vs non-monsoon if useful);
  - levers, with an estimated effect: second shift on the most critical structure task (−15% duration); aluminium formwork for slabs (−20% on S-tasks); and resequencing finishes (allow FIN to start 30 days earlier).

  Re-run the simulation for each lever, with a fixed seed.

### A · `list_projects`

All projects with status, budget (formatted), dates, and for live projects a one-line health summary (forecast loss and on-time probability). Keep it cheap, using fewer runs.

### B · `run_scenario(repo, settings, project_id, brent_change_pct, steel_inputs_change_pct=0, start_month="2027-01", hold_months=6, fade_months=4)`

- **Pass-through:** estimate it per material from `purchase_rates()` and `driver_index()`. The control is steel_raw for steel, cement_dem for cement, and none for the others; `max_lag` = 2.
- **Shock paths:** build them over `material_plan.months`. Use `simulate` (n = 4000, seed 1) for P10/P50/P90, and `scenario` for the point estimate and the quarterly profile.
- **Levers** (as in `demo_v03.py`, using the scenario response):
  - rate lock, 9 months at a 2% premium;
  - forward-buy, with a 300 MT storage cap;
  - defer bitumen by 3 months, at ₹2 L per month delay cost;
  - the price rise on unsold flats needed to recover the P50, using `sales_drivers` fitted on `repo.units()` for the price coefficient. Unsold value = the sum of price over unsold units of the project.
- **Outputs:** elasticities with s.e. (table), totals P10/P50/P90, by material, by quarter, levers ranked by net effect (negative means "don't"), and the % of remaining material spend.
- **Combined figures (so the LLM never adds numbers):** for a live project, `data.loss_after_shock` = loss_outlook's forecast-loss draws (20,000, seed 11) + this scenario's impact draws (`simulate(...)["total_draws"]`), paired draw by draw, with P10/P50/P90 and P(loss), before and after; it is in the headline and the first summary line, with a caveat that past overrun already contains ordinary escalation (the figure leans high). `data.implied_3m_change` gives each material's purchase-rate change and Brent's level change over the shock's first 3 months (point response), and `data.similar_cases_situation` = {steel_3m, brent_3m} (rises only) is the situation to search past steel-spike cases with; `similar_cases_situation(...)` computes the same without the Monte Carlo.
- **Validation:** reject unknown projects, changes outside −80% … +300%, and a non-zero change with hold_months + fade_months = 0, with `ValueError`.
- **Known deviation from the engine reference (intelligence_v03.md):** the demo database prices flats at area × ₹6,500/sft × exp(rel_price) (realistic per-sft prices), while `demo_v03` uses ₹1.6 Cr × exp(rel_price). P15's unsold value is therefore about half the reference's (₹140.18 Cr vs ₹279.93 Cr), and the price rise needed to recover the war P50 about double (0.87% vs 0.44%). Deliberate; every other figure (totals, by material, levers) matches the reference within rounding and is pinned by `test_war_scenario_matches_the_engine_reference`.

### B · `find_similar_cases(repo, settings, kind, project_id=None, situation=None, k=8)`

- **The situation:** without one, use the live project's current situation:
  - stage from progress;
  - steel_3m and brent_3m from the last 3 months of `purchase_rates` and `driver_index`;
  - cpi = 1 / (EAC/budget) ≈ 0.97 is acceptable as a constant if not derivable;
  - spi from schedule progress vs plan, or 0.93;
  - sales_vs_plan from units sold in the last 6 months vs a plan of 9 per month;
  - collection_delay = 42;
  - labour_gap = 0.05;
  - monsoon from the month.

  Overrides come from `situation`.
- **Search:** use `CaseBase(repo.cases(), CASE_FEATURES)` and `search` with `profile=SITUATION_PROFILES[kind]`.
- **Counts are always labelled with their scope:** the headline leads with "N <kind> episodes recorded in M past projects" (then the similar ones, or "none is close to P15's current situation"); the evidence line reads "Case base: 114 recorded episodes of all kinds (41 sales-slowdown, 40 slab-cycle-slip, 33 steel-spike) …"; data carries `n_episodes_of_kind`, `n_episodes_all_kinds` and `case_counts_by_kind`. With no situation given and nothing close, `data.typical_onset` repeats the search at the kind's median onset situation, and a summary line says so.
- **Outputs:**
  - repeated (cases, projects);
  - neighbours (project, month, action, outcome, similarity, matches_on, differs_on);
  - outcomes by action (median, range, takeaway);
  - `lopo_validation` for that kind (improvement with profiles vs equal weights), cached per process;
  - the situation used.

### B · `sales_diagnosis(repo, settings, project_id, tower=None, typology=None)`

- **Model:** fit `sales_drivers` on all units (cached per process). Report the effects table (speed ×, 95% CI, price equivalent); show price per +10%.
- **Gap:** if tower and/or typology is given, use `explain_gap` (group vs the rest of the same project, same typology if given). Report the observed ratio, the explained factor, the top contributors, and the unexplained factor.
- **Recommendations:**
  - the price cut to restore pace;
  - target stacks: the units in the group with the lowest model score that are unsold;
  - a design brief.
- **Validation:** `lopo` C-index (cached).
- **Without a tower or typology:** rank the project's towers × typologies by booking pace, and diagnose the slowest one.

### C · `grounding.py`

- `extract_numbers(text) -> list[Number]` parses ₹ amounts with Cr/L/lakh/crore suffixes (also hyphenated: "₹1.2-crore"), percentages, multipliers (×1.6, 1.6×), plain numbers, ranges and number words (double, triple, half, a third, two thirds, a quarter of, thirteen–twenty, "twelve lakh"). It ignores years only in a year context (in/by/from/since/until/of …, a month, quarter, FY, bracket or range: "2050 flats" is checked), dates (YYYY-MM, YYYY-MM-DD), list markers, and tool, project and tower IDs (P15, T3, §5).
- `allowed_numbers(tool_outputs: list[dict])` collects every number from the outputs (recursively, from values and from numbers inside strings) into pools **by kind** (inr, pct, mult, num). An answer number matches only its own kind's pool: a Cr/L numeral never grounds a %, a × or a plain count ("8.3%" cannot borrow the digits of ₹8.30 Cr). Fractions ↔ percentages, Cr ↔ L, raw `*_pct` values as %, and integer ratios as % under ratio keys; small integers 0–12 for plain counts (configurable).
- `check(answer, tool_outputs) -> {"grounded", "ungrounded", "wrong_direction", "mislabelled", "checked"}` uses a tolerance of max(0.5% relative, half of the last displayed digit). `wrong_direction`: a rupee amount called a saving/fall where every matching tool figure is a loss/overrun (or the reverse). `mislabelled`: a count above 12 tied to a case kind ("114 steel-spike episodes") that no tool output ties to that kind. grounded only when all three lists are empty. `memory_notes` checks LLM-phrased notes with the same function.

### C · `agent.ask(question, repo, settings, llm=None, history=None, prior_outputs=None) -> dict`

**LLM mode:**
- The system prompt states the role, today's data date, that the live project is P15, and the rules "use tools for every number; never invent numbers; if a tool cannot answer, say so", **no arithmetic** (never add or combine figures, even from two tools; quote run_scenario's loss after the shock), **quote counts with their label**, the war default (Brent +30%, steel inputs +15%), and follow-ups quote only this conversation's tool numbers.
- House rules are applied to the model's calls deterministically (and noted in the trace entry as `applied`): a war/conflict question with no figure for a driver gets the war default on run_scenario when the model leaves it out or at 0; a find_similar_cases(steel-spike) call without a situation after run_scenario gets the scenario's `similar_cases_situation`.
- The model sees an allow-list of each output (headline, summary, tables, evidence, caveats, and named aggregates of `data`), never row-level records; counterparty names are aliased (Vendor V1 …) and mapped back in the answer.
- A reply cut off at the token limit (OpenRouter `finish_reason: "length"`, or no content after spending the budget on reasoning) is retried once by the client with a larger budget and `reasoning: {"effort": "low"}`; if still cut off it is never shown: the answer is composed from the tool text, with `mode: "offline-fallback"` and `fallback` = the reason. Default `PI_MAX_OUTPUT_TOKENS` is 8000.
- Grounding sources: this turn's tool outputs, the earlier turns' outputs passed in `prior_outputs` (the API keeps them per `conversation_id`, server side), and the numeric scenario inputs of successful calls only (never free-text arguments, failed calls or unknown tools).
- The answer follows the 6-part structure: What will happen / Why / Has it happened before / What worked / What to do now / How sure we are. Parts may be omitted when they do not apply.
- The tool loop runs up to `settings.max_tool_rounds`. Tool calls go through `call_tool`, and tool outputs go back as JSON strings, truncated to ≤ 12,000 characters per call.
- **Grounding:** check the final text. If any number is ungrounded, do one repair round: tell the LLM the exact ungrounded numbers, and ask it to rewrite using only tool numbers. If it still fails, return the answer with `grounded=False` and the list.

**Offline mode** (`llm` is None): a keyword router maps the question to tools and arguments:
- oil, Brent, war, conflict, steel price, escalation, or any material (oil, diesel, steel, TMT, rebar, cement, bitumen) with a % or a rise word ("steel goes up 20%") → `run_scenario`, parsing % values from the text with defaults Brent +30% and steel inputs +15% when "war" is mentioned; "Brent hits $120" is a change from today's Brent; a % on cement or bitumen is not sent to Brent (not a driver: the cost outlook is shown with a note);
- happened before, similar, past, lesson, learn → `find_similar_cases` (kind by keywords); a steel-spike search about a shock uses the situation the shock implies (run_scenario's `similar_cases_situation`);
- sell, sales, booking, tower, 2BHK/3BHK, facing → `sales_diagnosis` (parse tower T\d and typology);
- loss, overrun, budget, EAC, cost, billing / over-billing, early warning, flags → `loss_outlook`;
- delay, handover, on time, schedule, possession, completion, "when will … be ready/done" → `delivery_outlook`;
- lesson, memory, remember, learn → `search_memory`;
- otherwise `list_projects` plus help.

The answer is composed from each tool's headline, summary, tables (as Markdown) and evidence, in the same 6-part order, so it is grounded by construction.

**Returns:** `{"answer_md", "mode": "llm"|"offline"|"offline-fallback", "model", "tool_trace": [{"tool", "arguments", "headline", "applied"?, "error"?}], "tool_outputs": [...], "grounded", "ungrounded", "wrong_direction", "mislabelled", "fallback", "usage"}`

**Tests** use `FakeLLM` (tool call → tool result → final answer), cover the repair round, and cover the offline router for each intent.

### D · `scenario_parser.parse_scenario(text, llm=None) -> dict`

- **Output:** a dict valid for `run_scenario`'s arguments (except `project_id`, which defaults to `"P15"` unless a project is named).
- **LLM mode:** `json_mode` with a strict instruction and schema; validate and clamp, falling back to the offline parser on invalid JSON.
- **Offline:** regex patterns such as:
  - "oil|brent|crude … +30%" or "30 percent";
  - "steel … 15%";
  - "for N months";
  - "from Jan 2027" or "2027-01";
  - "war|conflict|Iran", which with no steel figure implies steel inputs +15%.

  Returns the spec plus `"parsed_by": "llm"|"rules"` and the `"assumptions"` filled in.

### D · `memory_notes` (MeMo-style reflection memory, without fine-tuning)

`build_memory(repo, settings, llm=None) -> {"notes": n, "by_step": {...}}` builds notes from `repo.cases()` and `repo.decision_log()`, following MeMo's steps. In LLM mode, use `llm` with `json_mode` per batch:
1. Direct lessons: one QA per decision (question, answer, sources).
2. Consolidation per kind and action: one QA summarising outcomes across cases, with n, median and range computed deterministically and given to the LLM.
3. A self-containment check (a deterministic rule: the QA must name the kind and the action; fix or drop otherwise).
4. Cross-project combination: QA comparing actions for the same kind across projects.

In offline mode, generate the same QA deterministically from templates.

**Storage:** a SQLite table in `settings.var_dir / "memory.db"`, using FTS5 if available (fall back to LIKE), with provenance (sources: case ids and projects, step, model, created_at).

**Tool handler:** `search_memory(repo, settings, query, kind=None, k=5)` returns the standard output shape with the matched notes, and builds the memory first if it is empty. Keyword expansion uses a small construction thesaurus (steel = TMT = rebar; delay = slip = late; sale = booking).

### D · `ontology` (Auto-Ontology-lite)

- **`profile_schema(db_url)`** is deterministic. Per table it gives columns, types, row count, null rates (sampled), candidate keys (unique and non-null), and FK candidates from inclusion tests between `*_id` columns and the `id` columns of other tables.
- **`draft_semantic_layer(profile, llm=None)`** returns `{"status": "draft", "concepts": [{"term", "description", "synonyms", "maps_to": "table.column"}], "relationships": [...], "metrics": [{"name", "definition", "sql"}], "certification": "pending"}`. In LLM mode, use `json_mode` per batch of tables. Offline, use naming heuristics plus a built-in glossary for the known tables (budget, WO, bill, GRN, unit, case).
- **`save_draft(layer, settings) -> path`** writes to `var_dir / "semantic_layer.draft.json"`.

### E · API and UI

- **`pi_mvp/api.py` endpoints** from `create_app(settings=None)`:

  | Method | Endpoint | Behaviour |
  |---|---|---|
  | GET | `/api/health` | `settings.public()` plus table count |
  | GET | `/api/projects` | — |
  | POST | `/api/ask` | `{question}` → `agent.ask` |
  | POST | `/api/scenario` | `{text}` or the structured spec; parses with `scenario_parser` when text is given, then runs the scenario |
  | GET | `/api/loss/{pid}` | — |
  | GET | `/api/delivery/{pid}` | — |
  | GET | `/api/sales/{pid}?tower=&typology=` | — |
  | GET | `/api/cases?kind=&project_id=` | — |
  | GET | `/api/memory/search?q=&kind=` | — |
  | POST | `/api/memory/build` | — |
  | GET | `/api/ontology/profile` | — |
  | POST | `/api/ontology/draft` | — |
  | GET | `/` | Serves `ui/index.html` |

  - Building the demo DB on startup if it is missing is fine.
  - Use the LLM per `settings` (`make_llm`).
  - Errors return 400 with a message.
- **`pi_mvp/ui/`:** a single page (`index.html` plus `app.js` and `styles.css`, no build step and no external CDNs):
  - **Tabs:** Ask, Scenario lab, Pattern memory, Sales, Loss, Delivery, Ontology.
  - **Rendering:** tables, headline and summary. The Ask tab shows the answer (simple Markdown rendering), a "grounded ✓ / ungrounded ⚠" badge, the tool trace and the mode (AI or offline).
  - **Styling:** clean, readable and responsive; the theme supports light and dark.
- **`pi_mvp/cli.py`:** `python -m pi_mvp.cli demo-db | ask "<q>" | serve [--port 8765]`.
- **`mvp/run.sh`:** builds the demo DB if needed and starts uvicorn on 127.0.0.1:8765.
- **`tests/test_api.py`:** FastAPI TestClient, offline mode, each endpoint.

### F · Integrations

- **`integrations/auto_ontology/`:**
  - `README.md`: how to run NVIDIA Auto Ontology (`third_party/auto-ontology`, fetched by `scripts/pull_third_party.sh`) against the demo data, using **OpenRouter as the OpenAI-compatible model endpoint**. Explain what data leaves the machine (schema plus sampled values go to the model endpoint), and that it is for synthetic or approved data only.
  - `env.openrouter.template`: maps Auto Ontology's model-role variables to OpenRouter (base URL `https://openrouter.ai/api/v1`, the chat models above, and an embedding-model note). Check `third_party/auto-ontology/.env.example` for the variable names.
  - `load_demo_to_postgres.py`: copies the demo SQLite tables into a Postgres database given by URL, via SQLAlchemy, using `sqlite3` + `psycopg` if installed. Otherwise it writes CSV and a `.sql` loader that can be run with `docker exec psql`.
  - `compose.demo-db.yml`: a Postgres 17 service with the demo data loaded.
  - Validate with `docker compose -f ... config`. If Docker works, start the Postgres service, load the data, verify the row counts, then stop it.
- **`integrations/memo/`:**
  - `README.md`: how our memory notes relate to MeMo (`third_party/MeMo`); that training a MeMo memory model needs GPUs (Qwen2.5-14B, DeepSpeed); and how to export our notes in MeMo's QA format for a future GPU run.
  - `export_reflection_qa.py`: reads `var/memory.db` and writes JSONL in the QA format MeMo's `sft_training` expects. Inspect `third_party/MeMo/sft_training` for the format.
