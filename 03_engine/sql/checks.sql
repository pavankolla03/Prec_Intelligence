-- Checks run by scripts/pg_roundtrip_test.sh after loading synthetic data + engine outputs.
\pset footer off

\echo '--- row counts'
SELECT 'proj.project' AS table_name, count(*) FROM proj.project
UNION ALL SELECT 'proj.cost_txn', count(*) FROM proj.cost_txn
UNION ALL SELECT 'proj.material_txn', count(*) FROM proj.material_txn
UNION ALL SELECT 'proj.progress_measurement', count(*) FROM proj.progress_measurement
UNION ALL SELECT 'snap.project_snapshot', count(*) FROM snap.project_snapshot
UNION ALL SELECT 'snap.forecast', count(*) FROM snap.forecast
UNION ALL SELECT 'rules.rule_evaluation', count(*) FROM rules.rule_evaluation;

\echo '--- material balance for the live project (view proj.v_material_balance)'
SELECT b.material_code, round(b.received_qty, 1) AS received, round(b.issued_qty, 1) AS issued,
       round(b.stock_qty, 1) AS stock, round(b.unaccounted_qty, 1) AS unaccounted
FROM proj.v_material_balance b JOIN proj.project p USING (project_id)
WHERE p.project_code = 'P16' ORDER BY 1;

\echo '--- "what did we know, and when": monthly snapshots of P16'
SELECT s.as_of, round(s.cpi, 3) AS cpi, round(s.spi, 3) AS spi, round(s.pct_complete_actual, 3) AS pct_complete
FROM snap.project_snapshot s JOIN proj.project p USING (project_id)
WHERE p.project_code = 'P16' ORDER BY s.as_of;

\echo '--- learning loop: back-test forecasts in the ledger scored against outcomes (view snap.v_forecast_accuracy)'
SELECT count(*) AS forecasts, round(avg(abs_pct_error) * 100, 2) AS mape_pct,
       round(avg(within_p10_p90::int) * 100, 0) AS p10_p90_coverage_pct
FROM snap.v_forecast_accuracy;

\echo '--- append-only enforcement on the forecast ledger (an UPDATE must be rejected)'
DO $$
BEGIN
  UPDATE snap.forecast SET p50 = p50 * 0.9;
  RAISE EXCEPTION 'immutability NOT enforced';
EXCEPTION WHEN raise_exception THEN
  IF SQLERRM LIKE '%append-only%' THEN RAISE NOTICE 'OK: snap.forecast rejected UPDATE (%).', SQLERRM;
  ELSE RAISE; END IF;
END $$;

\echo '--- hash-chained audit log'
INSERT INTO audit.event_log (action, entity, entity_id, details) VALUES ('INGEST', 'src.source_file', 'demo', '{"rows": 10}');
INSERT INTO audit.event_log (action, entity, entity_id, details) VALUES ('EXPORT', 'snap.forecast', 'P16', '{"format": "pdf"}');
SELECT bool_and(prev_hash IS NOT DISTINCT FROM lag_hash) AS audit_chain_intact
FROM (SELECT prev_hash, lag(event_hash) OVER (ORDER BY event_id) AS lag_hash FROM audit.event_log) s;

\echo '--- row-level security: an application session sees only its own organisation'
SET ROLE pi_app;
SELECT set_config('app.org_id', '00000000-0000-0000-0000-000000000000', false) AS session_org;
SELECT count(*) AS projects_visible_to_another_org FROM proj.project;
RESET ROLE;
SELECT set_config('app.org_id', (SELECT org_id::text FROM core.organization LIMIT 1), false) AS session_org;
SET ROLE pi_app;
SELECT count(*) AS projects_visible_to_own_org FROM proj.project;
RESET ROLE;

\echo '--- v2.0: Budget–WO–Billed–Paid view, ra_bill arithmetic check, missed demands, PII-free booking (synthetic rows)'
DO $$
DECLARE pid uuid; org uuid; loc uuid; bv uuid; wo uuid; party uuid; cc text; sv uuid; plan uuid; u uuid; bk uuid; rb uuid;
BEGIN
  SELECT project_id, org_id INTO pid, org FROM proj.project WHERE project_code = 'P16';
  SELECT party_id INTO party FROM core.party LIMIT 1;
  SELECT cost_code INTO cc FROM ref.cost_code LIMIT 1;
  INSERT INTO proj.work_location (project_id, location_code, kind) VALUES (pid, 'T2', 'tower') RETURNING work_location_id INTO loc;
  INSERT INTO proj.budget_version (project_id, version_code, version_no, approved_at, total_inr, budget_stage)
    VALUES (pid, 'V2-2026-01', 99, '2026-01-15', 180000000, 'V2') RETURNING budget_version_id INTO bv;
  INSERT INTO proj.budget_line (budget_version_id, cost_code, amount_inr, work_location_id, client_head_code)
    VALUES (bv, cc, 180000000, loc, 'MEP');
  INSERT INTO proj.contract (project_id, party_id, contract_no, contract_type, value_inr, contract_kind, cost_code,
                             work_location_id, client_head_code, awarded_on)
    VALUES (pid, party, 'WO-MEP-T2', 'item_rate', 194400000, 'work_order', cc, loc, 'MEP', '2025-03-01') RETURNING contract_id INTO wo;
  INSERT INTO proj.ra_bill (contract_id, bill_no, bill_date, gross_inr, retention_inr, adv_recovery_inr, net_inr, certified)
    VALUES (wo, 'RA01', '2025-06-30', 10000000, 500000, 1000000, 8500000, true) RETURNING ra_bill_id INTO rb;
  INSERT INTO proj.ra_bill (contract_id, bill_no, bill_date, gross_inr, retention_inr, adv_recovery_inr, net_inr, certified)
    VALUES (wo, 'RA01-DUP', '2025-06-30', 10000000, 500000, 1000000, 8500000, false);
  INSERT INTO proj.vendor_payment (contract_id, pay_date, amount_inr, kind) VALUES (wo, '2025-02-20', 19440000, 'advance');
  INSERT INTO proj.vendor_payment (contract_id, ra_bill_id, pay_date, amount_inr, kind) VALUES (wo, rb, '2025-07-30', 8500000, 'bill');
  BEGIN
    INSERT INTO proj.ra_bill (contract_id, bill_no, bill_date, gross_inr, net_inr, certified) VALUES (wo, 'BAD', '2025-07-31', 100, 50, true);
    RAISE EXCEPTION 'ra_bill arithmetic NOT enforced';
  EXCEPTION WHEN check_violation THEN RAISE NOTICE 'OK: ra_bill with gross - deductions <> net rejected';
  END;
  INSERT INTO proj.schedule_version (project_id, version_code, data_date, source_system)
    VALUES (pid, 'MSP-2026-11', '2026-11-01', 'msp') RETURNING schedule_version_id INTO sv;
  INSERT INTO proj.schedule_activity (schedule_version_id, activity_id, name, original_duration_days, remaining_duration_days,
                                      pct_complete, msp_uid, stage_code, is_milestone, start_date, finish_date)
    VALUES (sv, '37', 'T2 · Slab 5 cast', 0, 0, 1, 37, 'T2-M5', true, '2026-03-10', '2026-03-10');
  INSERT INTO proj.payment_plan (project_id, plan_code) VALUES (pid, 'CLP-T2') RETURNING payment_plan_id INTO plan;
  INSERT INTO proj.payment_plan_milestone VALUES (plan, 1, 'Booking', 0.10, 'booking', NULL), (plan, 4, 'Slab 5', 0.10, 'stage', 'T2-M5');
  INSERT INTO proj.unit (project_id, work_location_id, unit_no, floor) VALUES (pid, loc, 'T2-0501', 5) RETURNING unit_id INTO u;
  INSERT INTO proj.booking (unit_id, payment_plan_id, source_booking_ref, buyer_ref, booking_date, agreement_value_inr)
    VALUES (u, plan, 'BK0001', 'B-7f3a', '2025-05-02', 15000000) RETURNING booking_id INTO bk;
  INSERT INTO proj.customer_demand (booking_id, milestone_seq, due_date, amount_inr) VALUES (bk, 1, '2025-05-02', 1500000);
END $$;
SELECT head, round(budget_inr / 1e7, 2) AS budget_cr, round(committed_inr / 1e7, 2) AS committed_cr,
       round(balance_inr / 1e7, 2) AS balance_cr, round(billed_inr / 1e7, 2) AS billed_cr, round(paid_inr / 1e7, 2) AS paid_cr,
       round(payable_inr / 1e7, 2) AS payable_cr
FROM proj.v_budget_wo_billed_paid WHERE head = 'MEP';
DO $$ BEGIN
  IF (SELECT billed_inr FROM proj.v_budget_wo_billed_paid WHERE head = 'MEP') <> 10000000 THEN
    RAISE EXCEPTION 'uncertified duplicate bill counted in billed'; END IF;
  IF (SELECT count(*) FROM proj.v_missed_demand) <> 1 THEN RAISE EXCEPTION 'missed demand not found'; END IF;
  IF EXISTS (SELECT 1 FROM information_schema.columns WHERE table_schema = 'proj' AND table_name = 'booking'
             AND column_name ~ '(name|phone|pan|aadhaar|email)') THEN RAISE EXCEPTION 'buyer PII column present'; END IF;
  RAISE NOTICE 'OK: v2.0 view excludes uncertified bill; 1 missed Slab-5 demand found; booking has no PII columns';
END $$;
SELECT milestone, due_date, round(amount_inr / 1e5, 2) AS amount_lakh FROM proj.v_missed_demand;
