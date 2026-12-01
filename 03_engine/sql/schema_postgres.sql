-- =====================================================================================
-- Precision Intelligence — canonical construction data model (PostgreSQL 16/17/18)
-- =====================================================================================
-- Design principles
--  1. Provenance: every fact row points to the ingest batch / source file it came from.
--  2. Lineage: derived numbers carry value_kind = ACTUAL | CALCULATED | FORECAST | ASSUMPTION | EXPERT.
--  3. Append-only facts: corrections are reversing/adjusting entries, never UPDATEs (accounting style).
--  4. Versioned plans: budgets, BOQs, schedules, norms and rules are immutable versions.
--  5. Bitemporal where it matters: valid_from/valid_to (business time) + recorded_at (system time).
--  6. Immutable snapshots + forecast ledger: "what did we know, and what did we predict, on date X?"
--  7. Isolation: one database per customer appliance; org_id + RLS for Precision's multi-client
--     consulting instance (see the RLS section at the end).
-- Tested by scripts/pg_roundtrip_test.sh (creates a throwaway cluster, loads synthetic data).
-- =====================================================================================

CREATE EXTENSION IF NOT EXISTS pgcrypto;    -- digest() for hash chains
CREATE EXTENSION IF NOT EXISTS ltree;       -- hierarchical codes (WBS, taxonomies)
CREATE EXTENSION IF NOT EXISTS btree_gist;  -- exclusion constraints over validity ranges

CREATE SCHEMA IF NOT EXISTS core;   -- organisations, users, parties
CREATE SCHEMA IF NOT EXISTS ref;    -- reference & master data (units, materials, cost codes, norms)
CREATE SCHEMA IF NOT EXISTS src;    -- raw ingestion, provenance, data-quality issues
CREATE SCHEMA IF NOT EXISTS proj;   -- project facts (BOQ, budget, cost, material, progress, schedule, quality)
CREATE SCHEMA IF NOT EXISTS snap;   -- snapshots, model registry, forecast ledger, outcomes
CREATE SCHEMA IF NOT EXISTS rules;  -- rule definitions, evaluations, alerts
CREATE SCHEMA IF NOT EXISTS audit;  -- tamper-evident audit log

CREATE DOMAIN core.value_kind AS text
  CHECK (VALUE IN ('ACTUAL','CALCULATED','FORECAST','ASSUMPTION','EXPERT'));

CREATE OR REPLACE FUNCTION core.forbid_mutation() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
  RAISE EXCEPTION '% on %.% is not allowed: this table is append-only (insert a correcting row instead)',
    TG_OP, TG_TABLE_SCHEMA, TG_TABLE_NAME;
END $$;

-- ------------------------------------------------------------------ core
CREATE TABLE core.organization (
  org_id        uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  org_code      text NOT NULL UNIQUE,
  name          text NOT NULL,
  org_type      text NOT NULL CHECK (org_type IN ('builder','developer','contractor','pmc','consultant')),
  created_at    timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE core.app_user (
  user_id       uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  org_id        uuid NOT NULL REFERENCES core.organization,
  idp_subject   text NOT NULL UNIQUE,          -- subject id from the identity provider (Keycloak/OIDC)
  display_name  text NOT NULL,
  is_active     boolean NOT NULL DEFAULT true,
  created_at    timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE core.role (
  role_code     text PRIMARY KEY,              -- e.g. org_admin, project_manager, qs, finance, viewer, auditor
  description   text NOT NULL
);

CREATE TABLE core.user_role (
  user_role_id  uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  user_id       uuid NOT NULL REFERENCES core.app_user,
  role_code     text NOT NULL REFERENCES core.role,
  project_id    uuid,                          -- NULL = all projects of the org (FK added after proj.project)
  granted_by    uuid REFERENCES core.app_user,
  granted_at    timestamptz NOT NULL DEFAULT now(),
  revoked_at    timestamptz
);

CREATE TABLE core.party (                      -- suppliers, contractors, consultants, clients
  party_id      uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  org_id        uuid NOT NULL REFERENCES core.organization,
  party_code    text NOT NULL,
  legal_name    text NOT NULL,
  party_type    text NOT NULL CHECK (party_type IN ('supplier','contractor','labour_contractor','consultant','client')),
  gstin         text,                          -- business identifier (not personal data for companies)
  is_individual boolean NOT NULL DEFAULT false,-- true => personal data under DPDP; minimise fields
  contact_ref   text,                          -- pointer to a contact vault, never raw phone/Aadhaar here
  created_at    timestamptz NOT NULL DEFAULT now(),
  UNIQUE (org_id, party_code)
);

-- ------------------------------------------------------------------ ref (master data)
CREATE TABLE ref.uom (
  uom_code       text PRIMARY KEY,             -- kg, t, bag, m3, cft, brass, m2, sqft, m, rft, nos, litre, day
  dimension      text NOT NULL CHECK (dimension IN ('mass','volume','area','length','count','package','time')),
  to_base_factor numeric NOT NULL CHECK (to_base_factor > 0),  -- base: kg, m3, m2, m, nos, day
  description    text
);

CREATE TABLE ref.uom_alias (
  alias          text PRIMARY KEY,             -- normalised spelling seen in source data: 'cum', 'sft', 'mt', 'rmt'
  uom_code       text NOT NULL REFERENCES ref.uom
);

CREATE TABLE ref.material_class (              -- taxonomy: CEMENT, STEEL.REBAR, AGGREGATE.COARSE, ...
  class_code     text PRIMARY KEY,
  parent_code    text REFERENCES ref.material_class,
  path           ltree NOT NULL,
  name           text NOT NULL
);
CREATE INDEX material_class_path_gist ON ref.material_class USING gist (path);

CREATE TABLE ref.material (
  material_id       uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  material_code     text NOT NULL UNIQUE,      -- canonical code, e.g. STL-FE500D-12
  class_code        text NOT NULL REFERENCES ref.material_class,
  name              text NOT NULL,
  base_uom          text NOT NULL REFERENCES ref.uom,
  spec              jsonb NOT NULL DEFAULT '{}'::jsonb,  -- {"grade":"Fe500D","dia_mm":12}
  kg_per_bag        numeric,                   -- cement: 50 (bag weight)
  kg_per_m          numeric,                   -- rebar: d^2/162.2
  density_t_per_m3  numeric,                   -- bulk density for volume<->mass (ASSUMPTION until calibrated)
  is_active         boolean NOT NULL DEFAULT true,
  valid_from        date NOT NULL DEFAULT DATE '2000-01-01',
  valid_to          date
);

CREATE TABLE ref.cost_code (                   -- Precision canonical cost breakdown structure (CBS)
  cost_code      text PRIMARY KEY,             -- e.g. 03.STEEL
  parent_code    text REFERENCES ref.cost_code,
  path           ltree NOT NULL,
  name           text NOT NULL,
  cost_type      text NOT NULL CHECK (cost_type IN ('material','labour','subcontract','equipment','overhead','mixed')),
  sort_order     int NOT NULL DEFAULT 0
);

CREATE TABLE ref.activity_type (               -- unit-rate activities that consume materials
  activity_code  text PRIMARY KEY,             -- e.g. RCC_M20_SITE, BRICK_230_CM16, PLASTER_12_CM14
  name           text NOT NULL,
  unit_of_work   text NOT NULL REFERENCES ref.uom,
  cost_code      text NOT NULL REFERENCES ref.cost_code,
  description    text
);

CREATE TABLE ref.norm_set (
  norm_set_id    uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  name           text NOT NULL,
  version        text NOT NULL,
  status         text NOT NULL CHECK (status IN ('draft','approved','retired')),
  approved_by    uuid REFERENCES core.app_user,
  approved_at    timestamptz,
  notes          text,
  UNIQUE (name, version)
);

CREATE TABLE ref.consumption_norm (            -- theoretical consumption per unit of work
  norm_id               uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  norm_set_id           uuid NOT NULL REFERENCES ref.norm_set,
  activity_code         text NOT NULL REFERENCES ref.activity_type,
  material_id           uuid NOT NULL REFERENCES ref.material,
  qty_per_unit          numeric NOT NULL CHECK (qty_per_unit >= 0),
  uom_code              text NOT NULL REFERENCES ref.uom,
  allowable_wastage_pct numeric NOT NULL DEFAULT 0 CHECK (allowable_wastage_pct BETWEEN 0 AND 100),
  value_kind            core.value_kind NOT NULL DEFAULT 'ASSUMPTION',
  source                text NOT NULL,         -- citation (IS 10067, CPWD DAR, client mix design ...)
  UNIQUE (norm_set_id, activity_code, material_id)
);

CREATE TABLE ref.price_index (                 -- e.g. WPI steel / cement series (Office of the Economic Adviser)
  index_code     text NOT NULL,
  period         date NOT NULL,
  value          numeric NOT NULL,
  source         text NOT NULL,
  PRIMARY KEY (index_code, period)
);

-- ------------------------------------------------------------------ src (ingestion & provenance)
CREATE TABLE src.source_file (
  source_file_id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  org_id         uuid NOT NULL REFERENCES core.organization,
  project_id     uuid,                         -- FK added after proj.project
  original_name  text NOT NULL,
  media_type     text NOT NULL,
  sha256         char(64) NOT NULL,            -- content address; file stored at objects/<sha256>
  size_bytes     bigint NOT NULL CHECK (size_bytes >= 0),
  storage_uri    text NOT NULL,
  source_system  text NOT NULL CHECK (source_system IN ('excel','csv','tally_xml','tally_json','p6_xer','mpp','mspdi_xml',
                                                         'ifc','dxf','pdf','sap_odata','zoho_api','acc_api','manual')),
  classification text NOT NULL DEFAULT 'confidential' CHECK (classification IN ('internal','confidential','restricted')),
  received_at    timestamptz NOT NULL DEFAULT now(),
  uploaded_by    uuid REFERENCES core.app_user,
  retention_until date,
  UNIQUE (org_id, sha256)                      -- the same file is never ingested twice by accident
);

CREATE TABLE src.ingest_batch (
  batch_id        uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  source_file_id  uuid NOT NULL REFERENCES src.source_file,
  parser          text NOT NULL,               -- e.g. boq_excel_v3, tally_daybook_xml_v1
  parser_version  text NOT NULL,
  mapping_version text,
  started_at      timestamptz NOT NULL DEFAULT now(),
  finished_at     timestamptz,
  status          text NOT NULL CHECK (status IN ('running','succeeded','partially_succeeded','failed','rolled_back')),
  rows_read       int NOT NULL DEFAULT 0,
  rows_loaded     int NOT NULL DEFAULT 0,
  rows_rejected   int NOT NULL DEFAULT 0
);

CREATE TABLE src.raw_row (                     -- verbatim staging copy: every canonical row can be traced back
  batch_id   uuid NOT NULL REFERENCES src.ingest_batch,
  sheet      text NOT NULL DEFAULT '',
  row_no     int  NOT NULL,
  payload    jsonb NOT NULL,
  row_sha256 char(64) NOT NULL,
  PRIMARY KEY (batch_id, sheet, row_no)
);

CREATE TABLE ref.material_alias (              -- learned mapping dictionary: the compounding MDM asset
  alias_id      uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  org_id        uuid REFERENCES core.organization,   -- NULL = global alias shared across clients
  alias_norm    text NOT NULL,                 -- normalised description text
  material_id   uuid NOT NULL REFERENCES ref.material,
  match_method  text NOT NULL CHECK (match_method IN ('exact','rule','fuzzy','manual')),
  confidence    numeric NOT NULL CHECK (confidence BETWEEN 0 AND 1),
  confirmed_by  uuid REFERENCES core.app_user,
  confirmed_at  timestamptz,
  UNIQUE NULLS NOT DISTINCT (org_id, alias_norm)
);

CREATE TABLE ref.cost_code_map (               -- source account / BOQ head -> canonical cost code, versioned
  map_id         uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  org_id         uuid NOT NULL REFERENCES core.organization,
  source_system  text NOT NULL,
  source_code    text NOT NULL,                -- e.g. Tally ledger "Steel Purchase A/c"
  source_label   text,
  cost_code      text NOT NULL REFERENCES ref.cost_code,
  confidence     numeric NOT NULL DEFAULT 1 CHECK (confidence BETWEEN 0 AND 1),
  confirmed_by   uuid REFERENCES core.app_user,
  valid_from     date NOT NULL,
  valid_to       date,
  recorded_at    timestamptz NOT NULL DEFAULT now(),
  EXCLUDE USING gist (org_id WITH =, source_system WITH =, source_code WITH =,
                      daterange(valid_from, valid_to, '[)') WITH &&)   -- no overlapping mappings
);

-- ------------------------------------------------------------------ proj (project facts)
CREATE TABLE proj.project (
  project_id           uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  org_id               uuid NOT NULL REFERENCES core.organization,
  project_code         text NOT NULL,
  name                 text NOT NULL,
  project_type         text NOT NULL CHECK (project_type IN ('villa','independent_house','apartment','commercial','mixed_use')),
  floors_above_ground  int  NOT NULL CHECK (floors_above_ground >= 0),
  basements            int  NOT NULL DEFAULT 0,
  built_up_area_sqft   numeric NOT NULL CHECK (built_up_area_sqft > 0),
  quality_grade        text NOT NULL CHECK (quality_grade IN ('standard','premium','luxury')),
  structural_system    text NOT NULL CHECK (structural_system IN ('rcc_frame','load_bearing','steel','precast','hybrid')),
  location_zone        text NOT NULL,          -- e.g. HYD-West, HYD-North
  contract_scope       text NOT NULL CHECK (contract_scope IN ('turnkey','material_and_labour','labour_only','pmc')),
  rera_registration_no text,
  start_date           date NOT NULL,
  planned_finish_date  date NOT NULL,
  status               text NOT NULL CHECK (status IN ('planned','in_progress','completed','on_hold','cancelled')),
  currency             char(3) NOT NULL DEFAULT 'INR',
  created_at           timestamptz NOT NULL DEFAULT now(),
  UNIQUE (org_id, project_code),
  CHECK (planned_finish_date > start_date)
);
ALTER TABLE src.source_file ADD FOREIGN KEY (project_id) REFERENCES proj.project;
ALTER TABLE core.user_role ADD FOREIGN KEY (project_id) REFERENCES proj.project;

CREATE TABLE proj.building (
  building_id        uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  project_id         uuid NOT NULL REFERENCES proj.project,
  building_code      text NOT NULL,
  name               text NOT NULL,
  floors             int,
  built_up_area_sqft numeric,
  UNIQUE (project_id, building_code)
);

CREATE TABLE proj.wbs_node (
  wbs_id       uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  project_id   uuid NOT NULL REFERENCES proj.project,
  building_id  uuid REFERENCES proj.building,
  wbs_code     text NOT NULL,                  -- client's own code, kept verbatim
  path         ltree NOT NULL,
  name         text NOT NULL,
  cost_code    text REFERENCES ref.cost_code,  -- canonical mapping (enables cross-project comparison)
  UNIQUE (project_id, wbs_code)
);
CREATE INDEX wbs_path_gist ON proj.wbs_node USING gist (path);

CREATE TABLE proj.boq_item (
  boq_item_id     uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  project_id      uuid NOT NULL REFERENCES proj.project,
  boq_version     text NOT NULL DEFAULT 'ORIGINAL',
  item_no         text NOT NULL,
  description     text NOT NULL,               -- verbatim client text
  wbs_id          uuid REFERENCES proj.wbs_node,
  activity_code   text REFERENCES ref.activity_type,
  cost_code       text NOT NULL REFERENCES ref.cost_code,
  uom_code        text NOT NULL REFERENCES ref.uom,
  quantity        numeric NOT NULL CHECK (quantity >= 0),
  rate_inr        numeric NOT NULL CHECK (rate_inr >= 0),
  amount_inr      numeric GENERATED ALWAYS AS (quantity * rate_inr) STORED,
  source_batch_id uuid REFERENCES src.ingest_batch,
  UNIQUE (project_id, boq_version, item_no)
);

CREATE TABLE proj.budget_version (
  budget_version_id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  project_id        uuid NOT NULL REFERENCES proj.project,
  version_code      text NOT NULL,             -- ORIGINAL, REV1, REV2 ...
  version_no        int  NOT NULL CHECK (version_no >= 0),
  approved_at       date NOT NULL,
  total_inr         numeric NOT NULL CHECK (total_inr > 0),
  contingency_inr   numeric NOT NULL DEFAULT 0,
  reason            text,
  recorded_at       timestamptz NOT NULL DEFAULT now(),
  UNIQUE (project_id, version_no)
);

CREATE TABLE proj.budget_line (
  budget_line_id    uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  budget_version_id uuid NOT NULL REFERENCES proj.budget_version,
  cost_code         text NOT NULL REFERENCES ref.cost_code,
  wbs_id            uuid REFERENCES proj.wbs_node,
  amount_inr        numeric NOT NULL,
  UNIQUE NULLS NOT DISTINCT (budget_version_id, cost_code, wbs_id)
);

CREATE TABLE proj.budget_phasing (             -- baseline S-curve: planned cumulative % per cost code per period
  budget_version_id uuid NOT NULL REFERENCES proj.budget_version,
  cost_code         text NOT NULL REFERENCES ref.cost_code,
  period_end        date NOT NULL,
  planned_cum_pct   numeric NOT NULL CHECK (planned_cum_pct BETWEEN 0 AND 1),
  PRIMARY KEY (budget_version_id, cost_code, period_end)
);

CREATE TABLE proj.contract (
  contract_id    uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  project_id     uuid NOT NULL REFERENCES proj.project,
  party_id       uuid NOT NULL REFERENCES core.party,
  contract_no    text NOT NULL,
  contract_type  text NOT NULL CHECK (contract_type IN ('item_rate','lump_sum','labour_rate','cost_plus')),
  scope          text,
  value_inr      numeric NOT NULL,
  retention_pct  numeric DEFAULT 5,
  start_date     date,
  end_date       date,
  UNIQUE (project_id, contract_no)
);

CREATE TABLE proj.purchase_order (
  po_id          uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  project_id     uuid NOT NULL REFERENCES proj.project,
  party_id       uuid NOT NULL REFERENCES core.party,
  po_no          text NOT NULL,
  po_date        date NOT NULL,
  status         text NOT NULL CHECK (status IN ('draft','issued','partially_received','closed','cancelled')),
  source_batch_id uuid REFERENCES src.ingest_batch,
  UNIQUE (project_id, po_no)
);

CREATE TABLE proj.po_line (
  po_line_id     uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  po_id          uuid NOT NULL REFERENCES proj.purchase_order,
  line_no        int  NOT NULL,
  material_id    uuid NOT NULL REFERENCES ref.material,
  qty            numeric NOT NULL CHECK (qty > 0),
  uom_code       text NOT NULL REFERENCES ref.uom,
  rate_inr       numeric NOT NULL CHECK (rate_inr >= 0),
  tax_pct        numeric NOT NULL DEFAULT 18,
  delivery_due   date,
  UNIQUE (po_id, line_no)
);

CREATE TABLE proj.material_txn (               -- GRN receipts, site issues, returns, transfers, stock counts
  txn_id          uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  project_id      uuid NOT NULL REFERENCES proj.project,
  material_id     uuid NOT NULL REFERENCES ref.material,
  txn_type        text NOT NULL CHECK (txn_type IN ('RECEIPT','ISSUE','RETURN','TRANSFER_IN','TRANSFER_OUT','STOCK_COUNT','ADJUSTMENT')),
  txn_date        date NOT NULL,
  qty             numeric NOT NULL,            -- in uom_code (converted to base uom by the engine)
  uom_code        text NOT NULL REFERENCES ref.uom,
  rate_inr        numeric,                     -- receipts: landed rate per uom (excl. GST)
  party_id        uuid REFERENCES core.party,
  doc_no          text,                        -- GRN / invoice / issue slip number
  po_line_id      uuid REFERENCES proj.po_line,
  activity_code   text REFERENCES ref.activity_type,
  source_batch_id uuid REFERENCES src.ingest_batch,
  value_kind      core.value_kind NOT NULL DEFAULT 'ACTUAL',
  recorded_at     timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX material_txn_proj_mat ON proj.material_txn (project_id, material_id, txn_date);

CREATE TABLE proj.cost_txn (                   -- financial actuals (from Tally/ERP/invoices/RA bills)
  cost_txn_id     uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  project_id      uuid NOT NULL REFERENCES proj.project,
  txn_date        date NOT NULL,
  cost_code       text NOT NULL REFERENCES ref.cost_code,
  wbs_id          uuid REFERENCES proj.wbs_node,
  party_id        uuid REFERENCES core.party,
  amount_inr      numeric NOT NULL,            -- negative only on reversal rows
  txn_kind        text NOT NULL CHECK (txn_kind IN ('invoice','ra_bill','payroll','petty_cash','journal','accrual')),
  doc_no          text,
  source_system   text NOT NULL DEFAULT 'csv',
  source_ref      text,                        -- voucher id in the source system
  reverses_id     uuid REFERENCES proj.cost_txn,
  source_batch_id uuid REFERENCES src.ingest_batch,
  recorded_at     timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX cost_txn_proj_date ON proj.cost_txn (project_id, txn_date);

CREATE TABLE proj.progress_measurement (       -- physical progress => earned value
  progress_id     uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  project_id      uuid NOT NULL REFERENCES proj.project,
  as_of           date NOT NULL,
  cost_code       text REFERENCES ref.cost_code,
  activity_code   text REFERENCES ref.activity_type,
  measured_qty    numeric,                     -- cumulative executed quantity (units of activity)
  pct_complete    numeric CHECK (pct_complete BETWEEN 0 AND 1),
  method          text NOT NULL CHECK (method IN ('ra_bill','site_survey','milestone','engineer_estimate')),
  value_kind      core.value_kind NOT NULL DEFAULT 'ACTUAL',
  recorded_at     timestamptz NOT NULL DEFAULT now(),
  CHECK (cost_code IS NOT NULL OR activity_code IS NOT NULL)
);
CREATE INDEX progress_proj_asof ON proj.progress_measurement (project_id, as_of);

CREATE TABLE proj.schedule_version (
  schedule_version_id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  project_id          uuid NOT NULL REFERENCES proj.project,
  version_code        text NOT NULL,           -- BASELINE, UPD-2026-10 ...
  data_date           date NOT NULL,
  is_baseline         boolean NOT NULL DEFAULT false,
  source_system       text NOT NULL DEFAULT 'excel',
  source_batch_id     uuid REFERENCES src.ingest_batch,
  UNIQUE (project_id, version_code)
);

CREATE TABLE proj.schedule_activity (
  activity_uid            uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  schedule_version_id     uuid NOT NULL REFERENCES proj.schedule_version,
  activity_id             text NOT NULL,
  name                    text NOT NULL,
  cost_code               text REFERENCES ref.cost_code,
  original_duration_days  numeric NOT NULL CHECK (original_duration_days >= 0),
  remaining_duration_days numeric NOT NULL CHECK (remaining_duration_days >= 0),
  pct_complete            numeric NOT NULL DEFAULT 0 CHECK (pct_complete BETWEEN 0 AND 1),
  actual_start            date,
  actual_finish           date,
  crash_days_max          numeric NOT NULL DEFAULT 0,
  crash_cost_per_day_inr  numeric,
  UNIQUE (schedule_version_id, activity_id)
);

CREATE TABLE proj.activity_dependency (
  schedule_version_id uuid NOT NULL REFERENCES proj.schedule_version,
  pred_activity_id    text NOT NULL,
  succ_activity_id    text NOT NULL,
  dep_type            text NOT NULL DEFAULT 'FS' CHECK (dep_type IN ('FS','SS','FF','SF')),
  lag_days            numeric NOT NULL DEFAULT 0,
  PRIMARY KEY (schedule_version_id, pred_activity_id, succ_activity_id),
  FOREIGN KEY (schedule_version_id, pred_activity_id) REFERENCES proj.schedule_activity (schedule_version_id, activity_id),
  FOREIGN KEY (schedule_version_id, succ_activity_id) REFERENCES proj.schedule_activity (schedule_version_id, activity_id),
  CHECK (pred_activity_id <> succ_activity_id)
);

CREATE TABLE proj.labour_daily (               -- aggregate counts only: no worker names/IDs (DPDP minimisation)
  labour_id    uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  project_id   uuid NOT NULL REFERENCES proj.project,
  work_date    date NOT NULL,
  trade        text NOT NULL CHECK (trade IN ('mason','carpenter','bar_bender','helper','electrician','plumber','painter','tiler','other')),
  party_id     uuid REFERENCES core.party,     -- labour contractor
  headcount    int  NOT NULL CHECK (headcount >= 0),
  mandays      numeric NOT NULL CHECK (mandays >= 0),
  cost_inr     numeric,
  UNIQUE NULLS NOT DISTINCT (project_id, work_date, trade, party_id)
);

CREATE TABLE proj.equipment_usage (
  usage_id       uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  project_id     uuid NOT NULL REFERENCES proj.project,
  equipment_type text NOT NULL,
  usage_date     date NOT NULL,
  hours          numeric NOT NULL CHECK (hours >= 0),
  cost_inr       numeric
);

CREATE TABLE proj.change_order (
  change_order_id  uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  project_id       uuid NOT NULL REFERENCES proj.project,
  co_no            text NOT NULL,
  raised_on        date NOT NULL,
  approved_on      date,
  status           text NOT NULL CHECK (status IN ('raised','approved','rejected','withdrawn')),
  reason_code      text NOT NULL CHECK (reason_code IN ('client_change','design_error','site_condition','scope_gap','statutory','other')),
  cost_impact_inr  numeric NOT NULL DEFAULT 0,
  time_impact_days numeric NOT NULL DEFAULT 0,
  description      text,
  UNIQUE (project_id, co_no)
);

CREATE TABLE proj.drawing_revision (
  drawing_rev_id  uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  project_id      uuid NOT NULL REFERENCES proj.project,
  drawing_no      text NOT NULL,
  revision        text NOT NULL,
  discipline      text NOT NULL CHECK (discipline IN ('architectural','structural','mep','landscape','other')),
  issued_on       date NOT NULL,
  reason          text,
  source_file_id  uuid REFERENCES src.source_file,
  UNIQUE (project_id, drawing_no, revision)
);

CREATE TABLE proj.quality_inspection (
  inspection_id  uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  project_id     uuid NOT NULL REFERENCES proj.project,
  activity_code  text REFERENCES ref.activity_type,
  inspected_on   date NOT NULL,
  checklist_code text NOT NULL,
  result         text NOT NULL CHECK (result IN ('pass','fail','conditional'))
);

CREATE TABLE proj.defect (
  defect_id            uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  project_id           uuid NOT NULL REFERENCES proj.project,
  inspection_id        uuid REFERENCES proj.quality_inspection,
  activity_code        text REFERENCES ref.activity_type,
  category             text NOT NULL,          -- honeycombing, cracks, dampness, alignment, finish, leak ...
  severity             text NOT NULL CHECK (severity IN ('minor','major','critical')),
  root_cause_code      text,                   -- controlled vocabulary, not free text
  responsible_party_id uuid REFERENCES core.party,
  detected_on          date NOT NULL,
  closed_on            date
);

CREATE TABLE proj.rework (
  rework_id     uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  defect_id     uuid NOT NULL REFERENCES proj.defect,
  cost_inr      numeric NOT NULL DEFAULT 0,
  mandays       numeric NOT NULL DEFAULT 0,
  delay_days    numeric NOT NULL DEFAULT 0
);

CREATE TABLE src.dq_issue (                    -- data-quality findings (never silently "fixed")
  dq_issue_id  uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  batch_id     uuid REFERENCES src.ingest_batch,
  project_id   uuid REFERENCES proj.project,
  check_code   text NOT NULL,                  -- e.g. DQ-UOM-UNKNOWN, DQ-DUP-INVOICE, DQ-DATE-RANGE
  severity     text NOT NULL CHECK (severity IN ('info','warning','error','blocker')),
  entity       text NOT NULL,
  entity_ref   text,
  message      text NOT NULL,
  status       text NOT NULL DEFAULT 'open' CHECK (status IN ('open','accepted','fixed','waived')),
  detected_at  timestamptz NOT NULL DEFAULT now(),
  resolved_by  uuid REFERENCES core.app_user,
  resolved_at  timestamptz,
  resolution_note text
);

-- ------------------------------------------------------------------ snap (learning loop)
CREATE TABLE snap.project_snapshot (           -- immutable month-end state of each project
  snapshot_id          uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  project_id           uuid NOT NULL REFERENCES proj.project,
  as_of                date NOT NULL,
  budget_version_id    uuid REFERENCES proj.budget_version,
  bac_inr              numeric NOT NULL,
  pv_inr               numeric NOT NULL,
  ev_inr               numeric NOT NULL,
  ac_inr               numeric NOT NULL,
  pct_complete_planned numeric NOT NULL,
  pct_complete_actual  numeric NOT NULL,
  cpi                  numeric,
  spi                  numeric,
  spi_t                numeric,                -- earned-schedule SPI(t)
  data_quality_score   numeric,
  engine_version       text NOT NULL,
  computed_at          timestamptz NOT NULL DEFAULT now(),
  UNIQUE (project_id, as_of)
);

CREATE TABLE snap.cost_code_snapshot (
  project_id  uuid NOT NULL REFERENCES proj.project,
  as_of       date NOT NULL,
  cost_code   text NOT NULL REFERENCES ref.cost_code,
  budget_inr  numeric NOT NULL,
  ev_inr      numeric NOT NULL,
  ac_inr      numeric NOT NULL,
  PRIMARY KEY (project_id, as_of, cost_code)
);

CREATE TABLE snap.model_version (              -- model registry: what produced a forecast, trained on what
  model_version_id  text PRIMARY KEY,          -- e.g. bayes-eac-1.0.0
  method            text NOT NULL,
  params            jsonb NOT NULL,
  training_projects text[] NOT NULL,
  training_sha256   char(64) NOT NULL,         -- hash of the exact training snapshot set
  validation        jsonb,                     -- leave-one-project-out metrics
  status            text NOT NULL CHECK (status IN ('candidate','approved','retired')),
  approved_by       uuid REFERENCES core.app_user,
  approved_at       timestamptz,
  created_at        timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE snap.forecast (                   -- immutable forecast ledger
  forecast_id        uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  project_id         uuid NOT NULL REFERENCES proj.project,
  as_of              date NOT NULL,
  target             text NOT NULL CHECK (target IN ('final_cost','final_duration','material_qty','completion_date','margin')),
  subject            text NOT NULL DEFAULT '',  -- e.g. material code when target = material_qty
  model_version_id   text NOT NULL REFERENCES snap.model_version,
  p10                numeric NOT NULL,
  p50                numeric NOT NULL,
  p90                numeric NOT NULL,
  prob_exceed_budget numeric CHECK (prob_exceed_budget BETWEEN 0 AND 1),
  unit               text NOT NULL,
  value_kind         core.value_kind NOT NULL DEFAULT 'FORECAST',
  inputs_sha256      char(64) NOT NULL,        -- hash of the exact inputs (reproducibility)
  explanation        jsonb NOT NULL,           -- weights, prior, observation, calibration used
  created_at         timestamptz NOT NULL DEFAULT now(),
  UNIQUE (project_id, as_of, target, subject, model_version_id),
  CHECK (p10 <= p50 AND p50 <= p90)
);

CREATE TABLE snap.project_outcome (            -- the ground truth the learning loop is scored against
  project_id            uuid PRIMARY KEY REFERENCES proj.project,
  final_cost_inr        numeric NOT NULL,
  actual_finish_date    date NOT NULL,
  final_duration_months numeric NOT NULL,
  final_margin_pct      numeric,
  closed_on             date NOT NULL,
  verified_by           uuid REFERENCES core.app_user,
  notes                 text
);

-- ------------------------------------------------------------------ rules
CREATE TABLE rules.rule_definition (
  rule_id        text NOT NULL,                -- MAT-001, COST-002, SCH-003 ...
  version        int  NOT NULL CHECK (version >= 1),
  title          text NOT NULL,
  module         text NOT NULL,
  subject        text NOT NULL CHECK (subject IN ('project','cost_code','material','activity','invoice_line')),
  body_toml      text NOT NULL,                -- the full decision table, as approved
  body_sha256    char(64) NOT NULL,
  status         text NOT NULL CHECK (status IN ('draft','approved','retired')),
  effective_from date NOT NULL,
  effective_to   date,
  owner          text NOT NULL,
  approved_by    uuid REFERENCES core.app_user,
  approved_at    timestamptz,
  PRIMARY KEY (rule_id, version)
);

CREATE TABLE rules.rule_test_result (
  rule_id        text NOT NULL,
  version        int  NOT NULL,
  test_name      text NOT NULL,
  passed         boolean NOT NULL,
  engine_version text NOT NULL,
  run_at         timestamptz NOT NULL DEFAULT now(),
  PRIMARY KEY (rule_id, version, test_name, run_at),
  FOREIGN KEY (rule_id, version) REFERENCES rules.rule_definition
);

CREATE TABLE rules.rule_evaluation (
  evaluation_id   uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  rule_id         text NOT NULL,
  version         int  NOT NULL,
  project_id      uuid NOT NULL REFERENCES proj.project,
  as_of           date NOT NULL,
  subject_ref     text NOT NULL,
  fired           boolean NOT NULL,
  severity        text,
  inputs          jsonb NOT NULL,              -- every input value with its value_kind
  outputs         jsonb NOT NULL,              -- impact, recommendation, matched row
  evidence_sha256 char(64) NOT NULL,
  evaluated_at    timestamptz NOT NULL DEFAULT now(),
  FOREIGN KEY (rule_id, version) REFERENCES rules.rule_definition
);

CREATE TABLE rules.alert (
  alert_id      uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  evaluation_id uuid NOT NULL REFERENCES rules.rule_evaluation,
  project_id    uuid NOT NULL REFERENCES proj.project,
  severity      text NOT NULL CHECK (severity IN ('low','medium','high','critical')),
  title         text NOT NULL,
  impact_inr    numeric,
  status        text NOT NULL DEFAULT 'open' CHECK (status IN ('open','acknowledged','actioned','dismissed','resolved')),
  assigned_to   uuid REFERENCES core.app_user,
  due_on        date,
  created_at    timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE rules.alert_action (
  action_id   uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  alert_id    uuid NOT NULL REFERENCES rules.alert,
  actor       uuid REFERENCES core.app_user,
  action      text NOT NULL CHECK (action IN ('comment','assign','acknowledge','dismiss','resolve','reopen')),
  note        text,
  acted_at    timestamptz NOT NULL DEFAULT now()
);

-- ------------------------------------------------------------------ audit (tamper-evident, hash-chained)
CREATE TABLE audit.event_log (
  event_id      bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  occurred_at   timestamptz NOT NULL DEFAULT now(),
  actor_user_id uuid,
  action        text NOT NULL,                 -- LOGIN, EXPORT, INGEST, RULE_APPROVE, MODEL_APPROVE, DELETE_REQUEST ...
  entity        text NOT NULL,
  entity_id     text,
  details       jsonb NOT NULL DEFAULT '{}'::jsonb,
  prev_hash     char(64),
  event_hash    char(64)
);

CREATE OR REPLACE FUNCTION audit.chain_hash() RETURNS trigger LANGUAGE plpgsql AS $$
DECLARE last_hash char(64);
BEGIN
  PERFORM pg_advisory_xact_lock(hashtext('audit.event_log'));
  SELECT event_hash INTO last_hash FROM audit.event_log ORDER BY event_id DESC LIMIT 1;
  NEW.prev_hash  := last_hash;
  NEW.event_hash := encode(digest(coalesce(last_hash,'') || NEW.occurred_at::text || coalesce(NEW.actor_user_id::text,'')
                    || NEW.action || NEW.entity || coalesce(NEW.entity_id,'') || NEW.details::text, 'sha256'), 'hex');
  RETURN NEW;
END $$;
CREATE TRIGGER event_log_chain BEFORE INSERT ON audit.event_log FOR EACH ROW EXECUTE FUNCTION audit.chain_hash();

-- append-only enforcement for facts, snapshots, ledger and audit
CREATE TRIGGER no_mutation BEFORE UPDATE OR DELETE ON proj.material_txn       FOR EACH ROW EXECUTE FUNCTION core.forbid_mutation();
CREATE TRIGGER no_mutation BEFORE UPDATE OR DELETE ON proj.cost_txn           FOR EACH ROW EXECUTE FUNCTION core.forbid_mutation();
CREATE TRIGGER no_mutation BEFORE UPDATE OR DELETE ON snap.project_snapshot   FOR EACH ROW EXECUTE FUNCTION core.forbid_mutation();
CREATE TRIGGER no_mutation BEFORE UPDATE OR DELETE ON snap.cost_code_snapshot FOR EACH ROW EXECUTE FUNCTION core.forbid_mutation();
CREATE TRIGGER no_mutation BEFORE UPDATE OR DELETE ON snap.forecast           FOR EACH ROW EXECUTE FUNCTION core.forbid_mutation();
CREATE TRIGGER no_mutation BEFORE UPDATE OR DELETE ON rules.rule_evaluation   FOR EACH ROW EXECUTE FUNCTION core.forbid_mutation();
CREATE TRIGGER no_mutation BEFORE UPDATE OR DELETE ON audit.event_log         FOR EACH ROW EXECUTE FUNCTION core.forbid_mutation();
-- Note: legally required erasure (DPDP) is executed by a privileged, audited maintenance role that
-- disables these triggers inside one transaction and writes an audit event; personal data is kept out
-- of these fact tables by design (party.contact_ref points to a separate erasable contact store).

-- ------------------------------------------------------------------ analytical views
CREATE VIEW proj.v_material_balance AS
WITH t AS (
  SELECT project_id, material_id,
         sum(qty) FILTER (WHERE txn_type IN ('RECEIPT','TRANSFER_IN','RETURN'))  AS received_qty,
         sum(qty) FILTER (WHERE txn_type IN ('ISSUE','TRANSFER_OUT'))           AS issued_qty,
         sum(qty * rate_inr) FILTER (WHERE txn_type = 'RECEIPT')
           / NULLIF(sum(qty) FILTER (WHERE txn_type = 'RECEIPT'), 0)           AS avg_rate_inr
  FROM proj.material_txn GROUP BY project_id, material_id
), last_count AS (
  SELECT DISTINCT ON (project_id, material_id) project_id, material_id, txn_date AS counted_on, qty AS stock_qty
  FROM proj.material_txn WHERE txn_type = 'STOCK_COUNT'
  ORDER BY project_id, material_id, txn_date DESC
)
SELECT t.project_id, m.material_code, t.received_qty, t.issued_qty, c.stock_qty, c.counted_on,
       t.received_qty - coalesce(t.issued_qty,0) - coalesce(c.stock_qty,0) AS unaccounted_qty,
       t.avg_rate_inr
FROM t JOIN ref.material m USING (material_id)
LEFT JOIN last_count c USING (project_id, material_id);

CREATE VIEW proj.v_cost_by_code AS
SELECT project_id, cost_code, sum(amount_inr) AS ac_inr, max(txn_date) AS last_txn_date
FROM proj.cost_txn GROUP BY project_id, cost_code;

CREATE VIEW snap.v_forecast_accuracy AS
SELECT f.forecast_id, p.project_code, f.as_of, f.target, f.model_version_id, f.p10, f.p50, f.p90,
       o.final_cost_inr AS actual,
       abs(f.p50 - o.final_cost_inr) / o.final_cost_inr AS abs_pct_error,
       (o.final_cost_inr BETWEEN f.p10 AND f.p90)       AS within_p10_p90
FROM snap.forecast f
JOIN snap.project_outcome o USING (project_id)
JOIN proj.project p USING (project_id)
WHERE f.target = 'final_cost';

-- ------------------------------------------------------------------ v2.0 additions (D16): SQL sync, MSP, commitments, sales, cash flow
-- Precision's monthly cycle: budget V0–V3 by head × location, MSP links, payment logics, WO/bills/payments,
-- bookings/demands/receipts, fund inputs, cash-flow projections and TVM. Buyers are pseudonymous (no names/phones).

CREATE TABLE src.sync_source (                 -- one client SQL database (read-only connection; secrets live in the vault)
  sync_source_id   uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  org_id           uuid NOT NULL REFERENCES core.organization,
  name             text NOT NULL,
  dialect          text NOT NULL CHECK (dialect IN ('mssql','mysql','postgresql','sqlite','other')),
  mapping_version  text NOT NULL,
  mapping_sha256   text NOT NULL,               -- hash of the TOML mapping file actually used
  UNIQUE (org_id, name)
);

CREATE TABLE src.sync_state (                  -- per source table: incremental watermark + schema fingerprint
  sync_source_id   uuid NOT NULL REFERENCES src.sync_source,
  source_table     text NOT NULL,
  watermark        text,                        -- last value of the watermark column (NULL => row-hash mode)
  schema_hash      text NOT NULL,
  rows_total       bigint NOT NULL DEFAULT 0,
  last_run_at      timestamptz NOT NULL,
  PRIMARY KEY (sync_source_id, source_table)
);

CREATE TABLE src.sync_run (                    -- append-only log of every sync (counts + issues)
  sync_run_id      uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  sync_source_id   uuid NOT NULL REFERENCES src.sync_source,
  source_table     text NOT NULL,
  run_at           timestamptz NOT NULL DEFAULT now(),
  fetched          int NOT NULL, inserted int NOT NULL, updated int NOT NULL, unchanged int NOT NULL, deleted int NOT NULL,
  issues           jsonb NOT NULL DEFAULT '[]'
);

CREATE TABLE proj.work_location (              -- tower / block / floor / SITE: the deck's "work location"
  work_location_id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  project_id       uuid NOT NULL REFERENCES proj.project,
  location_code    text NOT NULL,               -- T1, T2, T1-F05, SITE ...
  building_id      uuid REFERENCES proj.building,
  kind             text NOT NULL CHECK (kind IN ('tower','block','floor','zone','site')),
  UNIQUE (project_id, location_code)
);

ALTER TABLE proj.budget_version ADD COLUMN budget_stage text
  CHECK (budget_stage IN ('V0','V1','V2','V3','REV'));            -- V0 thumb rule, V1 on GFC, V2/V3 updates
ALTER TABLE proj.budget_line ADD COLUMN work_location_id uuid REFERENCES proj.work_location;
ALTER TABLE proj.budget_line ADD COLUMN client_head_code text;     -- client's category/head/sub-head, verbatim

CREATE TABLE proj.payment_logic (              -- template (project_id NULL) or awarded contract terms (contract_id set)
  payment_logic_id         uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  org_id                   uuid NOT NULL REFERENCES core.organization,
  project_id               uuid REFERENCES proj.project,
  contract_id              uuid REFERENCES proj.contract,
  cost_code                text REFERENCES ref.cost_code,
  advance_pct              numeric NOT NULL DEFAULT 0 CHECK (advance_pct BETWEEN 0 AND 1),
  advance_lead_months      int NOT NULL DEFAULT 1 CHECK (advance_lead_months >= 0),
  bill_cycle_months        int NOT NULL DEFAULT 1 CHECK (bill_cycle_months >= 1),
  credit_days              int NOT NULL DEFAULT 30 CHECK (credit_days >= 0),
  retention_pct            numeric NOT NULL DEFAULT 0 CHECK (retention_pct BETWEEN 0 AND 1),
  retention_release_months int NOT NULL DEFAULT 12,
  tds_pct                  numeric NOT NULL DEFAULT 0 CHECK (tds_pct BETWEEN 0 AND 1),
  gst_treatment            text NOT NULL DEFAULT 'cost' CHECK (gst_treatment IN ('cost','input_credit','exempt')),
  valid_from               date NOT NULL,
  value_kind               core.value_kind NOT NULL DEFAULT 'ASSUMPTION',   -- template = ASSUMPTION, awarded = ACTUAL
  CHECK (contract_id IS NULL OR project_id IS NOT NULL)
);

ALTER TABLE proj.contract ADD COLUMN contract_kind text NOT NULL DEFAULT 'work_order'
  CHECK (contract_kind IN ('work_order','purchase_order','service'));
ALTER TABLE proj.contract ADD COLUMN cost_code text REFERENCES ref.cost_code;
ALTER TABLE proj.contract ADD COLUMN work_location_id uuid REFERENCES proj.work_location;
ALTER TABLE proj.contract ADD COLUMN awarded_on date;
ALTER TABLE proj.contract ADD COLUMN client_head_code text;      -- client's head/sub-head, verbatim (links to budget)

CREATE TABLE proj.ra_bill (                    -- running-account bills against a WO (gross → deductions → net)
  ra_bill_id       uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  contract_id      uuid NOT NULL REFERENCES proj.contract,
  bill_no          text NOT NULL,
  bill_date        date NOT NULL,
  gross_inr        numeric NOT NULL CHECK (gross_inr >= 0),
  retention_inr    numeric NOT NULL DEFAULT 0,
  adv_recovery_inr numeric NOT NULL DEFAULT 0,
  tds_inr          numeric NOT NULL DEFAULT 0,
  net_inr          numeric NOT NULL,
  certified        boolean NOT NULL,
  source_deleted_at timestamptz,                -- tombstone: deleted at source, kept here for audit
  source_batch_id  uuid REFERENCES src.ingest_batch,
  UNIQUE (contract_id, bill_no),
  CHECK (abs(gross_inr - retention_inr - adv_recovery_inr - tds_inr - net_inr) < 1)
);

CREATE TABLE proj.vendor_payment (
  vendor_payment_id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  contract_id      uuid NOT NULL REFERENCES proj.contract,
  ra_bill_id       uuid REFERENCES proj.ra_bill,
  pay_date         date NOT NULL,
  amount_inr       numeric NOT NULL,
  kind             text NOT NULL CHECK (kind IN ('advance','bill','retention_release','other')),
  source_ref       text,
  source_batch_id  uuid REFERENCES src.ingest_batch,
  CHECK ((kind = 'bill') = (ra_bill_id IS NOT NULL))
);

ALTER TABLE proj.schedule_version ADD COLUMN recorded_at timestamptz NOT NULL DEFAULT now();  -- tiebreak for same data date
ALTER TABLE proj.schedule_activity ADD COLUMN msp_uid int;                 -- MS Project task UID
ALTER TABLE proj.schedule_activity ADD COLUMN client_head_code text;       -- MSP Text1 (budget code)
ALTER TABLE proj.schedule_activity ADD COLUMN work_location_id uuid REFERENCES proj.work_location;  -- MSP Text2
ALTER TABLE proj.schedule_activity ADD COLUMN stage_code text;             -- MSP Text3: triggers customer demands
ALTER TABLE proj.schedule_activity ADD COLUMN is_milestone boolean NOT NULL DEFAULT false;
ALTER TABLE proj.schedule_activity ADD COLUMN start_date date;
ALTER TABLE proj.schedule_activity ADD COLUMN finish_date date;
ALTER TABLE proj.schedule_activity ADD COLUMN baseline_start date;
ALTER TABLE proj.schedule_activity ADD COLUMN baseline_finish date;

CREATE TABLE proj.unit (                       -- saleable inventory
  unit_id          uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  project_id       uuid NOT NULL REFERENCES proj.project,
  work_location_id uuid REFERENCES proj.work_location,
  unit_no          text NOT NULL,
  floor            int,
  saleable_area_sqft numeric,
  UNIQUE (project_id, unit_no)
);

CREATE TABLE proj.payment_plan (               -- CLP, OTP, subvention ... (per tower where milestones differ)
  payment_plan_id  uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  project_id       uuid NOT NULL REFERENCES proj.project,
  plan_code        text NOT NULL,
  UNIQUE (project_id, plan_code)
);

CREATE TABLE proj.payment_plan_milestone (
  payment_plan_id  uuid NOT NULL REFERENCES proj.payment_plan,
  seq              int NOT NULL,
  name             text NOT NULL,
  pct              numeric NOT NULL CHECK (pct > 0 AND pct <= 1),
  trigger_kind     text NOT NULL CHECK (trigger_kind IN ('booking','agreement','stage','handover')),
  stage_code       text,                        -- = proj.schedule_activity.stage_code when trigger_kind = 'stage'
  PRIMARY KEY (payment_plan_id, seq),
  CHECK ((trigger_kind = 'stage') = (stage_code IS NOT NULL))
);

CREATE TABLE proj.booking (                    -- buyer is pseudonymous: buyer_ref only (DPDP minimisation, D07)
  booking_id       uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  unit_id          uuid NOT NULL REFERENCES proj.unit,
  payment_plan_id  uuid NOT NULL REFERENCES proj.payment_plan,
  source_booking_ref text NOT NULL,             -- booking id in the client system
  buyer_ref        text,                        -- opaque reference; never a name, phone, PAN or Aadhaar
  booking_date     date NOT NULL,
  agreement_value_inr numeric NOT NULL CHECK (agreement_value_inr > 0),
  cancelled_on     date,
  UNIQUE (unit_id, source_booking_ref)
);

CREATE TABLE proj.customer_demand (
  demand_id        uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  booking_id       uuid NOT NULL REFERENCES proj.booking,
  milestone_seq    int NOT NULL,
  due_date         date NOT NULL,
  amount_inr       numeric NOT NULL CHECK (amount_inr >= 0),
  UNIQUE (booking_id, milestone_seq)
);

CREATE TABLE proj.customer_receipt (
  receipt_id       uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  demand_id        uuid NOT NULL REFERENCES proj.customer_demand,
  received_date    date NOT NULL,
  amount_inr       numeric NOT NULL
);

CREATE TABLE proj.fund_input (                 -- promoter funds, loans, other inflows that are not sales
  fund_input_id    uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  project_id       uuid NOT NULL REFERENCES proj.project,
  entry_date       date NOT NULL,
  source_kind      text NOT NULL CHECK (source_kind IN ('promoter','loan','investor','other')),
  amount_inr       numeric NOT NULL
);

CREATE TABLE snap.cashflow_run (               -- one projection: scenario × schedule version × assumptions
  cashflow_run_id  uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  project_id       uuid NOT NULL REFERENCES proj.project,
  as_of            date NOT NULL,
  scenario_code    text NOT NULL,               -- e.g. A-sequential, B-simultaneous, velocity-6
  schedule_version_id uuid REFERENCES proj.schedule_version,
  budget_version_id   uuid REFERENCES proj.budget_version,
  assumptions      jsonb NOT NULL,              -- velocity, collection delay, floor, rate ...
  tvm_rate         numeric NOT NULL DEFAULT 0.12,
  tvm_method       text NOT NULL DEFAULT 'simple_to_end' CHECK (tvm_method IN ('simple_to_end','compound_to_end','pv_to_start')),
  tvm_budget_inr   numeric,
  peak_deficit_inr numeric,
  fund_input_needed_inr numeric,
  engine_version   text NOT NULL,
  computed_at      timestamptz NOT NULL DEFAULT now(),
  UNIQUE (project_id, as_of, scenario_code)
);

CREATE TABLE snap.cashflow_month (
  cashflow_run_id  uuid NOT NULL REFERENCES snap.cashflow_run,
  month            date NOT NULL CHECK (extract(day FROM month) = 1),
  inflow_inr       numeric NOT NULL,
  outflow_inr      numeric NOT NULL,
  balance_inr      numeric NOT NULL,
  value_kind       core.value_kind NOT NULL,    -- ACTUAL up to the data date, FORECAST after
  PRIMARY KEY (cashflow_run_id, month)
);

CREATE TRIGGER no_mutation BEFORE UPDATE OR DELETE ON src.sync_run        FOR EACH ROW EXECUTE FUNCTION core.forbid_mutation();
CREATE TRIGGER no_mutation BEFORE UPDATE OR DELETE ON snap.cashflow_run   FOR EACH ROW EXECUTE FUNCTION core.forbid_mutation();
CREATE TRIGGER no_mutation BEFORE UPDATE OR DELETE ON snap.cashflow_month FOR EACH ROW EXECUTE FUNCTION core.forbid_mutation();

-- Budget – Work order – Billed – Paid by head × location (deck step 13). Uncertified and source-deleted bills are excluded.
CREATE VIEW proj.v_budget_wo_billed_paid AS
WITH latest AS (
  SELECT DISTINCT ON (bv.project_id) bv.project_id, bv.budget_version_id
  FROM proj.budget_version bv ORDER BY bv.project_id, bv.version_no DESC),
bud AS (
  SELECT l.project_id, bl.client_head_code AS head, bl.work_location_id, sum(bl.amount_inr) AS budget_inr
  FROM latest l JOIN proj.budget_line bl USING (budget_version_id)
  GROUP BY 1, 2, 3),
wo AS (
  SELECT c.project_id, c.contract_id, c.client_head_code AS head, c.work_location_id, c.value_inr
  FROM proj.contract c WHERE c.contract_kind = 'work_order'),
bills AS (
  SELECT contract_id, sum(gross_inr) AS billed, sum(net_inr) AS net, sum(retention_inr) AS retention
  FROM proj.ra_bill WHERE certified AND source_deleted_at IS NULL GROUP BY 1),
pays AS (
  SELECT contract_id, sum(amount_inr) AS paid, sum(amount_inr) FILTER (WHERE kind = 'bill') AS bill_paid
  FROM proj.vendor_payment GROUP BY 1),
agg AS (
  SELECT wo.project_id, wo.head, wo.work_location_id, sum(wo.value_inr) AS committed_inr,
         sum(coalesce(b.billed, 0)) AS billed_inr, sum(coalesce(p.paid, 0)) AS paid_inr,
         sum(coalesce(b.net, 0) - coalesce(p.bill_paid, 0)) AS payable_inr, sum(coalesce(b.retention, 0)) AS retention_held_inr
  FROM wo LEFT JOIN bills b USING (contract_id) LEFT JOIN pays p USING (contract_id)
  GROUP BY 1, 2, 3)
SELECT coalesce(bud.project_id, agg.project_id) AS project_id, coalesce(bud.head, agg.head) AS head,
       coalesce(bud.work_location_id, agg.work_location_id) AS work_location_id,
       coalesce(bud.budget_inr, 0) AS budget_inr, coalesce(agg.committed_inr, 0) AS committed_inr,
       coalesce(bud.budget_inr, 0) - coalesce(agg.committed_inr, 0) AS balance_inr,
       coalesce(agg.billed_inr, 0) AS billed_inr, coalesce(agg.paid_inr, 0) AS paid_inr,
       coalesce(agg.payable_inr, 0) AS payable_inr, coalesce(agg.retention_held_inr, 0) AS retention_held_inr
FROM bud FULL JOIN agg ON agg.project_id = bud.project_id AND agg.head = bud.head
                      AND agg.work_location_id IS NOT DISTINCT FROM bud.work_location_id;

-- Demands that should exist (stage complete in the latest schedule) but were never raised (deck step 14).
CREATE VIEW proj.v_missed_demand AS
WITH latest_sched AS (
  SELECT DISTINCT ON (project_id) project_id, schedule_version_id, data_date
  FROM proj.schedule_version ORDER BY project_id, data_date DESC, recorded_at DESC)
SELECT b.booking_id, ppm.seq, ppm.name AS milestone, greatest(sa.finish_date, b.booking_date) AS due_date,
       b.agreement_value_inr * ppm.pct AS amount_inr
FROM proj.booking b
JOIN proj.unit u USING (unit_id)
JOIN latest_sched ls ON ls.project_id = u.project_id
JOIN proj.payment_plan_milestone ppm ON ppm.payment_plan_id = b.payment_plan_id AND ppm.trigger_kind = 'stage'
JOIN proj.schedule_activity sa ON sa.schedule_version_id = ls.schedule_version_id AND sa.stage_code = ppm.stage_code
WHERE b.cancelled_on IS NULL AND sa.pct_complete >= 1
  AND greatest(sa.finish_date, b.booking_date) < ls.data_date
  AND NOT EXISTS (SELECT 1 FROM proj.customer_demand d WHERE d.booking_id = b.booking_id AND d.milestone_seq = ppm.seq);

-- ------------------------------------------------------------------ row-level security (multi-client consulting instance)
-- The application sets: SET app.org_id = '<uuid>' per request (after authenticating the user).
-- Customer appliances are single-tenant (one database per customer), so RLS is defence-in-depth there.
ALTER TABLE proj.project ENABLE ROW LEVEL SECURITY;
CREATE POLICY org_isolation ON proj.project
  USING (org_id = current_setting('app.org_id', true)::uuid);

ALTER TABLE proj.cost_txn ENABLE ROW LEVEL SECURITY;
CREATE POLICY org_isolation ON proj.cost_txn
  USING (project_id IN (SELECT project_id FROM proj.project));   -- inherits project policy

ALTER TABLE proj.material_txn ENABLE ROW LEVEL SECURITY;
CREATE POLICY org_isolation ON proj.material_txn
  USING (project_id IN (SELECT project_id FROM proj.project));

ALTER TABLE snap.forecast ENABLE ROW LEVEL SECURITY;
CREATE POLICY org_isolation ON snap.forecast
  USING (project_id IN (SELECT project_id FROM proj.project));

ALTER TABLE proj.booking ENABLE ROW LEVEL SECURITY;
CREATE POLICY org_isolation ON proj.booking
  USING (unit_id IN (SELECT unit_id FROM proj.unit WHERE project_id IN (SELECT project_id FROM proj.project)));

ALTER TABLE snap.cashflow_run ENABLE ROW LEVEL SECURITY;
CREATE POLICY org_isolation ON snap.cashflow_run
  USING (project_id IN (SELECT project_id FROM proj.project));

-- Application role: no superuser, no BYPASSRLS, no DDL. Owner role runs migrations only.
DO $$ BEGIN
  IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'pi_app') THEN
    CREATE ROLE pi_app NOLOGIN NOSUPERUSER NOBYPASSRLS;
  END IF;
END $$;
GRANT USAGE ON SCHEMA core, ref, src, proj, snap, rules, audit TO pi_app;
GRANT SELECT ON ALL TABLES IN SCHEMA core, ref, src, proj, snap, rules TO pi_app;
GRANT INSERT ON ALL TABLES IN SCHEMA src, proj, snap, rules TO pi_app;
GRANT INSERT ON audit.event_log TO pi_app;
GRANT UPDATE ON rules.alert, src.dq_issue, src.ingest_batch TO pi_app;   -- workflow state only
