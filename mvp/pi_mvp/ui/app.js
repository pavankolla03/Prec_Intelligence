/* Precision Intelligence console (v4). Vanilla JS, no network beyond this server, no innerHTML. */
(function () {
  "use strict";
  const C = window.Charts;
  const DOMAIN_COLOURS = {
    macro_finance: "#4f7cff", materials_cost: "#e0803a", labour_execution: "#c2a400", approvals_regulatory: "#9b59b6",
    location_market: "#16a085", product_design: "#e05297", pricing_sales: "#2e9e4f", finance_contracts: "#5d6d7e",
    vendor_quality: "#b0503c", shocks_esg: "#d64541",
  };
  const TARGET_NAMES = { cost: "Cost", schedule: "Schedule", sales_velocity: "Sales velocity",
                         price_realisation: "Price realisation", cash: "Cash" };
  const EXAMPLES = [
    "Why is T3 selling slower than T1?",
    "What happens to budget and sales if home-loan rates rise 1% and steel rises 15%?",
    "Which factors drive cost overruns across our 15 projects?",
    "US-Iran war: oil +30%: impact on P15?",
    "Will P15 hand over on time and what is delaying it?",
    "Which factors matter most for selling 2BHK flats?",
  ];
  const state = { meta: null, domains: {}, project: null, tower: null, loaded: {}, es: null, towerRows: [], sort: null };
  const $ = id => document.getElementById(id);

  // ------------------------------------------------------------------------------------------------ helpers
  function h(tag, attrs, ...kids) {
    const n = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs || {})) {
      if (v === null || v === undefined || v === false) continue;
      if (k === "class") n.className = v;
      else if (k === "text") n.textContent = v;
      else if (k.startsWith("on")) n.addEventListener(k.slice(2), v);
      else if (k === "style") n.setAttribute("style", v);
      else n.setAttribute(k, v === true ? "" : String(v));
    }
    for (const kid of kids.flat()) {
      if (kid === null || kid === undefined || kid === false) continue;
      n.appendChild(typeof kid === "string" || typeof kid === "number" ? document.createTextNode(String(kid)) : kid);
    }
    return n;
  }
  const clear = n => { while (n.firstChild) n.removeChild(n.firstChild); return n; };
  const pct = (x, d) => (x === null || x === undefined ? "n/a" : (x * 100).toFixed(d === undefined ? 1 : d) + "%");
  const sgn = (x, d) => (x >= 0 ? "+" : "") + Number(x).toFixed(d === undefined ? 2 : d);
  function inr(x) {
    if (x === null || x === undefined) return "n/a";
    const a = Math.abs(x), s = x < 0 ? "-" : "";
    if (a >= 1e7) return `${s}₹${(a / 1e7).toFixed(2)} Cr`;
    if (a >= 1e5) return `${s}₹${(a / 1e5).toFixed(1)} L`;
    return `${s}₹${Math.round(a).toLocaleString("en-IN")}`;
  }
  function toast(msg) {
    const t = $("toast");
    t.textContent = msg;
    t.classList.add("show");
    clearTimeout(toast.timer);
    toast.timer = setTimeout(() => t.classList.remove("show"), 4000);
  }
  async function api(path, opts) {
    opts = opts || {};
    const init = { method: opts.method || "GET", headers: { Accept: "application/json" } };
    if (opts.body !== undefined) { init.body = JSON.stringify(opts.body); init.headers["Content-Type"] = "application/json"; }
    const r = await fetch(path, init);
    let data = null;
    try { data = await r.json(); } catch (e) { data = null; }
    if (!r.ok) throw new Error((data && data.error) || `HTTP ${r.status}`);
    return data;
  }
  function loading(target, text) { clear(target).appendChild(h("p", { class: "muted", text: text || "Loading…" })); }
  function fail(target, err) { clear(target).appendChild(h("p", { class: "badge contradicted", text: String(err.message || err) })); }
  const domainName = k => (state.domains[k] && state.domains[k].name) || k;
  const laneStyle = k => `--lane:${DOMAIN_COLOURS[k] || "var(--accent)"}`;

  /* A tiny Markdown renderer for answers: headings, bullets, bold, paragraphs and pipe tables. */
  function markdown(md) {
    const root = h("div");
    let list = null, table = null;
    const inline = text => {
      const span = h("span");
      text.split(/(\*\*[^*]+\*\*)/g).forEach(part => {
        if (part.startsWith("**") && part.endsWith("**")) span.appendChild(h("strong", { text: part.slice(2, -2) }));
        else if (part) span.appendChild(document.createTextNode(part));
      });
      return span;
    };
    for (const raw of String(md || "").split("\n")) {
      const line = raw.trimEnd();
      if (/^\s*\|/.test(line)) {
        if (/^\s*\|[\s|:-]+\|\s*$/.test(line)) continue;
        const cells = line.trim().replace(/^\||\|$/g, "").split("|").map(c => c.trim());
        if (!table) { table = h("table", { class: "data" }); root.appendChild(h("div", { class: "table-wrap" }, table));
          table.appendChild(h("tr", {}, cells.map(c => h("th", { text: c })))); }
        else table.appendChild(h("tr", {}, cells.map(c => h("td", {}, inline(c)))));
        continue;
      }
      table = null;
      const m = line.match(/^(#{1,4})\s+(.*)$/);
      if (m) { list = null; root.appendChild(h(m[1].length <= 2 ? "h2" : "h3", { text: m[2] })); continue; }
      const b = line.match(/^\s*[-*]\s+(.*)$/);
      if (b) { if (!list) { list = h("ul"); root.appendChild(list); } list.appendChild(h("li", {}, inline(b[1]))); continue; }
      list = null;
      if (line.trim()) root.appendChild(h("p", {}, inline(line)));
    }
    return root;
  }

  /* Any registry tool output: headline, summary, tables, caveats. */
  function toolCard(out, title) {
    const card = h("div", { class: "card" });
    if (title) card.appendChild(h("h3", { text: title }));
    card.appendChild(h("div", { class: "headline", text: out.headline || "" }));
    if (out.summary && out.summary.length) card.appendChild(h("ul", {}, out.summary.map(s => h("li", { text: s }))));
    (out.tables || []).forEach(t => card.appendChild(tableEl(t)));
    if (out.caveats && out.caveats.length) {
      card.appendChild(h("details", {}, h("summary", { class: "muted", text: "Caveats and evidence" }),
        h("ul", {}, out.caveats.concat(out.evidence || []).map(s => h("li", { class: "muted", text: s })))));
    }
    return card;
  }
  function tableEl(t) {
    const table = h("table", { class: "data" });
    table.appendChild(h("tr", {}, (t.columns || []).map(c => h("th", { text: c }))));
    (t.rows || []).slice(0, 60).forEach(r => table.appendChild(h("tr", {}, r.map(c => h("td", { text: c === null ? "" : String(c) })))));
    return h("div", {}, h("h3", { text: t.title || "" }), h("div", { class: "table-wrap" }, table));
  }

  // ------------------------------------------------------------------------------------------------ navigation
  function show(view) {
    document.querySelectorAll(".nav").forEach(b => {
      const on = b.dataset.view === view;
      b.classList.toggle("active", on);
      if (on) b.setAttribute("aria-current", "page"); else b.removeAttribute("aria-current");
    });
    document.querySelectorAll(".view").forEach(v => v.classList.toggle("active", v.id === `view-${view}`));
    const loaders = { atlas: loadAtlas, towers: loadTowers, health: loadHealth };
    if (loaders[view] && !state.loaded[view]) { state.loaded[view] = true; loaders[view](); }
    $("main").focus({ preventScroll: true });
  }

  // ------------------------------------------------------------------------------------------------ ask the swarm
  function startSwarm(question) {
    if (state.es) state.es.close();
    $("swarm").classList.remove("hidden");
    clear($("lanes")); clear($("board"));
    clear($("answer")).appendChild(h("p", { class: "muted", text: "Agents are working…" }));
    $("swarm-status").textContent = "planning…";
    $("ask-btn").disabled = true;
    const lanes = {}, cards = {};
    const body = { question, project_id: state.project, max_agents: Number($("agents").value), rounds: Number($("rounds").value) };
    api("/api/swarm", { method: "POST", body }).then(run => {
      $("swarm-status").textContent = `run ${run.run_id.slice(0, 8)} · ${run.mode === "ai" ? "AI · " + run.model : "offline agents"}`;
      const es = new EventSource(`/api/swarm/${run.run_id}/events`);
      state.es = es;
      const on = (kind, fn) => es.addEventListener(kind, ev => fn(JSON.parse(ev.data)));
      on("plan", e => {
        const p = e.payload;
        $("swarm-status").textContent += ` · targets: ${p.targets.map(t => TARGET_NAMES[t] || t).join(", ")} · planner: ${p.planner}`;
        p.domains.forEach(d => {
          const lane = h("div", { class: "lane busy", style: laneStyle(d) },
            h("span", { class: "count", text: "0" }), h("div", { class: "name", text: domainName(d) }),
            h("div", { class: "state", text: "planning" }));
          lanes[d] = lane; $("lanes").appendChild(lane);
        });
      });
      const laneState = (d, text, busy) => {
        const l = lanes[d]; if (!l) return;
        l.querySelector(".state").textContent = text;
        l.classList.toggle("busy", busy); l.classList.toggle("done", !busy);
      };
      on("thinking", e => laneState(e.agent, e.payload.status === "done" ? `round ${e.payload.round} done` : `round ${e.payload.round}: investigating`, e.payload.status !== "done"));
      on("tool_call", e => laneState(e.agent, `using ${e.payload.tool}`, true));
      on("error", e => laneState(e.agent, e.payload.degraded ? "offline fallback" : "error", true));
      on("finding", e => {
        const f = e.payload;
        const card = findingCard(f);
        cards[f.id] = card;
        $("board").prepend(card);
        if (lanes[f.agent]) { const c = lanes[f.agent].querySelector(".count"); c.textContent = String(Number(c.textContent) + 1); laneState(f.agent, "posted a finding", true); }
      });
      on("check", e => {
        const p = e.payload, card = cards[p.finding];
        if (card && p.check) { const b = card.querySelector(".chk"); b.className = `badge chk ${p.check}`; b.textContent = checkText(p.check); }
      });
      on("answer", () => { $("swarm-status").textContent += " · synthesising"; });
      const finish = () => {
        es.close(); $("ask-btn").disabled = false;
        Object.keys(lanes).forEach(d => laneState(d, "done", false));
        api(`/api/swarm/${run.run_id}`).then(renderAnswer).catch(err => fail($("answer"), err));
      };
      on("done", finish);
      es.addEventListener("end", () => es.close());
      es.onerror = () => { if (es.readyState === EventSource.CLOSED) return; es.close(); finish(); };
    }).catch(err => { $("ask-btn").disabled = false; fail($("answer"), err); });
  }
  const checkText = c => ({ supported: "✓ supported", contradicted: "✗ contradicted", inconclusive: "? inconclusive",
                            untested: "research only", conflict: "conflict" }[c] || c);
  function findingCard(f) {
    const ev = { research: "Research", data: "Our data", both: "Both" }[f.evidence] || f.evidence;
    return h("article", { class: "finding", style: laneStyle(f.domain) },
      h("div", { class: "meta" }, h("strong", { text: `${f.id} · ${domainName(f.agent)}` }),
        h("span", { text: `round ${f.round}` }), h("span", { class: `badge ${f.evidence}`, text: ev }),
        h("span", { class: `badge chk ${f.check}`, text: checkText(f.check) }),
        f.target ? h("span", { class: "badge", text: TARGET_NAMES[f.target] || f.target }) : null),
      h("div", { class: "claim", text: f.claim }),
      (f.factor_ids.length || f.builds_on.length) ? h("div", { class: "meta" },
        f.factor_ids.map(id => h("span", { class: "fchip", text: id })),
        f.builds_on.length ? h("span", { text: `builds on ${f.builds_on.join(", ")}` }) : null) : null);
  }
  function renderAnswer(res) {
    const box = clear($("answer"));
    if (res.error) { fail(box, new Error(res.error)); return; }
    box.appendChild(h("span", { class: `grounded ${res.grounded ? "ok" : "bad"}`,
      text: res.grounded ? "✓ Every number traced to a tool output" : `⚠ Ungrounded: ${res.ungrounded.join(", ")}` }));
    box.appendChild(h("span", { class: "muted", text: `  ${res.findings.length} findings · ${new Set(res.findings.map(f => f.domain)).size} domains · ${res.elapsed_s}s · ${res.mode}${res.model ? " · " + res.model : ""}` }));
    if (res.synthesis_note) box.appendChild(h("p", { class: "muted", text: res.synthesis_note }));
    if (Object.keys(res.degraded || {}).length) box.appendChild(h("p", { class: "muted", text: `Offline fallback for: ${Object.keys(res.degraded).map(domainName).join(", ")}` }));
    box.appendChild(markdown(res.answer_md));
    const ft = (res.factor_table || []).filter(r => r.contribution !== null && r.contribution !== undefined).slice(0, 12);
    if (ft.length) {
      box.appendChild(h("h3", { text: "Factor contributions (standardised effect; research prior where not measured)" }));
      box.appendChild(C.diverging(ft.map(r => ({ label: r.factor.replace(/\s*\(F-[A-Z0-9_-]+\)$/, "").slice(0, 34),
        value: r.contribution, color: DOMAIN_COLOURS[r.domain] })), { label: "factor contributions" }));
      const t = h("table", { class: "data" }, h("tr", {}, ["Factor", "Target", "Research says", "Our data says", "Agreement"].map(c => h("th", { text: c }))));
      res.factor_table.forEach(r => t.appendChild(h("tr", {}, [r.factor, TARGET_NAMES[r.target] || r.target, r.research, r.data]
        .map(c => h("td", { text: c })), h("td", {}, h("span", { class: `badge ${r.agreement === "research only" ? "untested" : r.agreement}`, text: r.agreement })))));
      box.appendChild(h("div", { class: "table-wrap" }, t));
    }
  }

  // ------------------------------------------------------------------------------------------------ factor atlas
  let atlasTimer = null;
  function loadAtlas() {
    const q = new URLSearchParams();
    if ($("atlas-q").value.trim()) q.set("q", $("atlas-q").value.trim());
    ["domain", "target", "priority"].forEach(k => { const v = $(`atlas-${k}`).value; if (v) q.set(k, v); });
    if ($("atlas-measurable").checked) q.set("measurable", "true");
    const grid = $("atlas-grid");
    loading(grid);
    api(`/api/factors?${q}`).then(res => {
      clear(grid);
      $("atlas-lead").textContent = `${res.n} factors shown. Arrows: what a rise in the factor does to each target. Badges: whether our 45-tower data agrees.`;
      if (!res.factors.length) grid.appendChild(h("p", { class: "muted", text: "No factors match these filters." }));
      res.factors.forEach(f => grid.appendChild(factorCard(f)));
    }).catch(err => fail(grid, err));
  }
  function factorCard(f) {
    const agree = f.agreement.map(a => a.agreement);
    const best = agree.includes("contradicted") ? "contradicted" : agree.includes("supported") ? "supported" : agree.length ? "inconclusive" : null;
    return h("button", { type: "button", class: "fcard", style: laneStyle(f.domain), onclick: () => openFactor(f.id) },
      h("div", { class: "row" }, h("span", { class: "fchip", text: f.id }), h("span", { class: "badge", text: f.priority }),
        f.measurable ? h("span", { class: "badge data", text: "in our data" }) : h("span", { class: "badge research", text: "research only" }),
        best ? h("span", { class: `badge ${best}`, text: checkText(best) }) : null),
      h("div", { class: "title", text: f.name }),
      h("div", { class: "row muted", text: domainName(f.domain) }),
      h("div", { class: "row" }, Object.entries(f.affects).map(([t, a]) =>
        h("span", { class: `arrow ${a.direction === "+" ? "up" : a.direction === "-" ? "down" : ""}`,
                    text: `${TARGET_NAMES[t] || t} ${a.direction === "+" ? "↑" : a.direction === "-" ? "↓" : "↕"}` }))));
  }
  function openFactor(id) {
    const body = clear($("drawer-body"));
    loading(body);
    $("drawer").classList.add("open"); $("drawer").setAttribute("aria-hidden", "false");
    $("drawer-close").focus();
    api(`/api/factors/${encodeURIComponent(id)}`).then(out => {
      const f = out.data.factor;
      clear(body);
      body.appendChild(h("div", { class: "meta" }, h("span", { class: "fchip", text: f.id }), " ", h("span", { class: "badge", text: domainName(f.domain) })));
      body.appendChild(h("h2", { id: "drawer-title", text: f.name }));
      body.appendChild(h("p", { text: f.mechanism || "" }));
      const res = h("section", {}, h("h3", { text: "Research effect" }));
      const t = h("table", { class: "data" }, h("tr", {}, ["Target", "Direction", "Strength", "Typical magnitude", "Lag"].map(c => h("th", { text: c }))));
      Object.entries(f.affects).forEach(([k, a]) => t.appendChild(h("tr", {}, [TARGET_NAMES[k] || k, a.direction, a.strength, a.typical_magnitude || "", a.lag || ""].map(c => h("td", { text: c || "" })))));
      res.appendChild(h("div", { class: "table-wrap" }, t));
      body.appendChild(res);
      if (out.data.estimates.length) {
        const sec = h("section", {}, h("h3", { text: "Our data (standardised effect, 95% CI; ◆ research prior)" }));
        sec.appendChild(C.forest(out.data.estimates.map(e => ({ label: `${e.label} → ${TARGET_NAMES[e.target]}`.slice(0, 32),
          est: e.std_effect, lo: e.std_effect - 1.96 * e.std_se, hi: e.std_effect + 1.96 * e.std_se, prior: e.research.prior_mean }))));
        sec.appendChild(h("ul", {}, out.data.estimates.map(e => h("li", {}, `${e.effect_text} · n ${e.n} · `, h("span", { class: `badge ${e.agreement}`, text: e.agreement })))));
        body.appendChild(sec);
      } else body.appendChild(h("section", {}, h("h3", { text: "Our data" }), h("p", { class: "muted", text: "Not measured in our tower data yet: see the data needed below." })));
      if ((f.leading_indicators || []).length) body.appendChild(h("section", {}, h("h3", { text: "Leading indicators" }), h("ul", {}, [].concat(f.leading_indicators).map(x => h("li", { text: typeof x === "string" ? x : JSON.stringify(x) })))));
      const need = f.internal_data || {};
      body.appendChild(h("section", {}, h("h3", { text: "Data needed" }),
        h("p", {}, h("strong", { text: "Have: " }), [].concat(need.existing || []).join(", ") || "none"),
        h("p", {}, h("strong", { text: "Missing: " }), [].concat(need.new_fields || []).join(", ") || "none")));
      const ev = (f.evidence || []).slice(0, 8);
      if (ev.length) body.appendChild(h("section", {}, h("h3", { text: "Sources" }), h("ul", {}, ev.map(e => h("li", {},
        h("span", { class: "badge", text: e.label || "" }), " ", e.claim || "", " ",
        /^https?:\/\//.test(e.url || "") ? h("a", { href: e.url, target: "_blank", rel: "noopener noreferrer", text: "source" }) : null)))));
      const nb = out.data.neighbours || { out: [], in: [] };
      const links = nb.out.concat(nb.in).filter(e => (e.to || e.from || "").startsWith("F-")).slice(0, 12);
      if (links.length) body.appendChild(h("section", {}, h("h3", { text: "Causal neighbours" }), h("div", { class: "chips" },
        links.map(e => h("button", { type: "button", onclick: () => openFactor(e.to || e.from), text: `${e.to ? "→" : "←"} ${e.name} (${e.sign})` })))));
    }).catch(err => fail(body, err));
  }
  function closeDrawer() { $("drawer").classList.remove("open"); $("drawer").setAttribute("aria-hidden", "true"); }

  // ------------------------------------------------------------------------------------------------ towers
  function loadTowers() {
    const target = $("tower-target").value;
    const table = $("tower-table");
    clear(table).appendChild(h("tr", {}, h("td", { class: "muted", text: "Loading…" })));
    api(`/api/towers?target=${target}`).then(out => {
      state.towerRows = out.data.towers.map((t, i) => ({ ...t, ...out.data.table[i] }));
      $("tower-summary").textContent = out.headline;
      drawTowerTable(target);
    }).catch(err => fail(table, err));
  }
  function drawTowerTable(target) {
    const table = clear($("tower-table"));
    const val = target === "sales_velocity" ? (v => `${v.toFixed(2)}/mo`) : (v => pct(v));
    const cols = [["rank", "#"], ["key", "Tower"], ["value", "Value"], ["percentile", "Pctile"], ["months_on_sale", "Months"], ["bookings", "Bookings"], [null, "Monthly bookings"]];
    table.appendChild(h("tr", {}, cols.map(([k, label]) => h("th", { scope: "col", tabindex: k ? "0" : null, text: label,
      onclick: k ? () => { const dir = state.sort && state.sort[0] === k ? -state.sort[1] : 1; state.sort = [k, dir];
        state.towerRows.sort((a, b) => (a[k] > b[k] ? 1 : a[k] < b[k] ? -1 : 0) * dir); drawTowerTable(target); } : null }))));
    state.towerRows.forEach(t => {
      const tr = h("tr", { class: "clickable", tabindex: "0" },
        h("td", { class: "num", text: t.rank }), h("td", { text: `${t.project_id}-${t.tower}` }), h("td", { class: "num", text: val(t.value) }),
        h("td", { class: "num", text: pct(t.percentile, 0) }), h("td", { class: "num", text: t.months_on_sale }), h("td", { class: "num", text: t.bookings }),
        h("td", {}, C.sparkline(t.monthly_bookings || [], { label: `monthly bookings ${t.project_id}-${t.tower}` })));
      const open = () => { table.querySelectorAll("tr.sel").forEach(r => r.classList.remove("sel")); tr.classList.add("sel"); openTower(t.project_id, t.tower); };
      tr.addEventListener("click", open);
      tr.addEventListener("keydown", e => { if (e.key === "Enter") open(); });
      table.appendChild(tr);
    });
  }
  function openTower(pid, tower) {
    const box = $("tower-profile");
    loading(box);
    api(`/api/towers/${pid}/${tower}`).then(out => {
      const d = out.data, a = d.attribution;
      clear(box);
      box.appendChild(h("h2", { text: `${pid}-${d.tower}` }));
      box.appendChild(h("p", { class: "headline", text: out.headline }));
      box.appendChild(h("div", { class: "kpis" }, Object.entries(d.outcomes).map(([k, o]) => h("div", { class: "kpi" },
        h("div", { class: "k", text: k.replace("_", " ") }), h("div", { class: "v", text: k === "sales_velocity" ? o.value.toFixed(2) : pct(o.value) }),
        h("div", { class: "r", text: `portfolio ${k === "sales_velocity" ? o.portfolio_mean.toFixed(2) : pct(o.portfolio_mean)} · pctile ${pct(o.percentile, 0)}` })))));
      const parts = a.parts.slice(0, 7), rest = a.parts.slice(7).reduce((s, p) => s + p.contribution, 0);
      const wf = parts.map(p => ({ label: p.label.slice(0, 30), value: p.contribution }))
        .concat([{ label: "Other factors", value: rest }, { label: "Unexplained (site-specific)", value: a.unexplained_log }]);
      box.appendChild(h("h3", { text: "Why: attribution of the sales-velocity gap (log-rate vs average tower)" }));
      box.appendChild(C.waterfall(wf, a.gap_log, { totalLabel: "Total gap" }));
      const z = Object.entries(d.z_scores).slice(0, 8);
      box.appendChild(h("h3", { text: "Factor values vs portfolio (z-scores)" }));
      box.appendChild(C.diverging(z.map(([k, v]) => ({ label: k.replace(/_/g, " "), value: v })), { labelWidth: 200, axisLabel: "portfolio average" }));
      box.appendChild(h("h3", { text: "Most similar towers" }));
      box.appendChild(h("ul", {}, d.similar.map(s => h("li", {}, h("a", { href: "#", onclick: ev => { ev.preventDefault(); openTower(s.project_id, s.tower); },
        text: `${s.project_id}-${s.tower}` }), ` · ${s.sales_velocity.toFixed(2)} bookings/mo · price realisation ${pct(s.price_realisation)} · slip ${pct(s.slip)}`))));
    }).catch(err => fail(box, err));
  }

  // ------------------------------------------------------------------------------------------------ what-if
  function sliders() { return Array.from(document.querySelectorAll("#whatif-form input[type=range]")); }
  function initSliders() {
    sliders().forEach(s => {
      const out = h("output", { for: s.id, text: s.value });
      document.querySelector(`label[for="${s.id}"]`).appendChild(out);
      s.addEventListener("input", () => { out.textContent = Number(s.value) > 0 ? `+${s.value}` : s.value; });
    });
  }
  function runWhatIf() {
    const changes = {};
    sliders().forEach(s => { const v = Number(s.value); if (v) changes[s.id.slice(3)] = v; });
    const box = $("wi-results");
    if (!Object.keys(changes).length) { clear(box).appendChild(h("p", { class: "muted", text: "Move at least one slider." })); return; }
    loading(box, "Running 2,000 simulations…");
    api("/api/whatif", { method: "POST", body: { changes, project_id: state.project, horizon_months: Number($("wi-horizon").value) } }).then(out => {
      const i = out.data.impacts;
      clear(box);
      box.appendChild(h("p", { class: "headline", text: out.headline }));
      const cards = [["Sales velocity", i.sales_velocity, v => pct(v)], ["Price realisation", i.price_realisation, v => pct(v, 2)],
                     ["Cost", i.cost, inr], ["Schedule", i.schedule, v => `${sgn(v, 0)} days`], ["Cash", i.cash, inr]];
      box.appendChild(h("div", { class: "kpis" }, cards.map(([k, q, f]) => h("div", { class: "kpi" }, h("div", { class: "k", text: k }),
        h("div", { class: "v", text: f(q.p50) }), C.rangeBar(q.p10, q.p50, q.p90, { label: `${k} P10 to P90` }),
        h("div", { class: "r", text: `P10 ${f(q.p10)} · P90 ${f(q.p90)}` })))));
      box.appendChild(toolCard(out, "Detail"));
    }).catch(err => fail(box, err));
  }

  // ------------------------------------------------------------------------------------------------ project health
  function loadHealth() {
    const box = clear($("health")), pid = state.project;
    [["Loss outlook", `/api/loss/${pid}`], ["Delivery outlook", `/api/delivery/${pid}`],
     ["Sales", `/api/sales/${pid}${state.tower ? "?tower=" + encodeURIComponent(state.tower) : ""}`]].forEach(([title, path]) => {
      const slot = h("div", { class: "card" }, h("p", { class: "muted", text: `${title}: loading…` }));
      box.appendChild(slot);
      api(path).then(out => slot.replaceWith(toolCard(out, title))).catch(err => fail(slot, err));
    });
  }
  function runScenario() {
    const text = $("sc-text").value.trim();
    if (!text) return;
    const slot = h("div", { class: "card" }, h("p", { class: "muted", text: "Running scenario…" }));
    $("health").prepend(slot);
    api("/api/scenario", { method: "POST", body: { text, project_id: state.project } })
      .then(out => slot.replaceWith(toolCard(out, `Scenario: ${text}`))).catch(err => fail(slot, err));
  }

  // ------------------------------------------------------------------------------------------------ memory & data
  function searchMemory() {
    const q = $("mem-q").value.trim(), box = $("memory");
    if (!q) return;
    loading(box);
    api(`/api/memory/search?q=${encodeURIComponent(q)}`).then(out => clear(box).appendChild(toolCard(out, "Memory"))).catch(err => fail(box, err));
  }
  function buildMemory() {
    const box = $("memory");
    loading(box, "Rebuilding memory…");
    api("/api/memory/build", { method: "POST", body: {} }).then(out => clear(box).appendChild(h("div", { class: "card" },
      h("div", { class: "headline", text: `Memory rebuilt: ${out.notes} notes.` })))).catch(err => fail(box, err));
  }
  function dataView(kind) {
    const box = $("data");
    loading(box);
    const done = out => clear(box).appendChild(out);
    if (kind === "validation") api("/api/validation").then(out => done(toolCard(out, "Validation against the planted truth"))).catch(err => fail(box, err));
    if (kind === "profile") api("/api/ontology/profile").then(p => {
      const t = h("table", { class: "data" }, h("tr", {}, ["Table", "Rows", "Columns", "Keys"].map(c => h("th", { text: c }))));
      p.tables.forEach(x => t.appendChild(h("tr", {}, [x.name, x.row_count, x.columns.length, (x.candidate_keys || []).map(k => k.join("+")).join(", ")].map(c => h("td", { text: String(c) })))));
      done(h("div", { class: "card" }, h("div", { class: "headline", text: `${p.tables.length} tables · ${p.relationships.length} relationships (${p.dialect})` }), h("div", { class: "table-wrap" }, t)));
    }).catch(err => fail(box, err));
    if (kind === "draft") api("/api/ontology/draft", { method: "POST", body: {} }).then(l => done(h("div", { class: "card" },
      h("div", { class: "headline", text: `Draft semantic layer (${l.status}, ${l.certification}): ${l.concepts.length} concepts, ${l.metrics.length} metrics; saved as ${l.saved_as}` }),
      h("ul", {}, l.concepts.slice(0, 40).map(c => h("li", {}, h("strong", { text: c.term }), ` → ${c.maps_to}: ${c.description}`)))))).catch(err => fail(box, err));
  }

  // ------------------------------------------------------------------------------------------------ boot
  function fillTowers() {
    const p = state.meta.projects.find(x => x.id === state.project);
    const sel = clear($("tower"));
    sel.appendChild(h("option", { value: "", text: "All towers" }));
    (p ? p.towers : []).forEach(t => sel.appendChild(h("option", { value: t, text: t })));
    state.tower = null;
  }
  function theme() {
    const root = document.documentElement;
    const dark = root.dataset.theme ? root.dataset.theme === "dark" : matchMedia("(prefers-color-scheme: dark)").matches;
    root.dataset.theme = dark ? "light" : "dark";
    try { localStorage.setItem("pi-theme", root.dataset.theme); } catch (e) { /* private mode */ }
  }
  async function boot() {
    try { const t = localStorage.getItem("pi-theme"); if (t) document.documentElement.dataset.theme = t; } catch (e) { /* ignore */ }
    document.querySelectorAll(".nav").forEach(b => b.addEventListener("click", () => show(b.dataset.view)));
    EXAMPLES.forEach(q => $("examples").appendChild(h("button", { type: "button", text: q, onclick: () => { $("question").value = q; startSwarm(q); } })));
    $("ask-form").addEventListener("submit", e => { e.preventDefault(); const q = $("question").value.trim(); if (q) startSwarm(q); });
    $("question").addEventListener("keydown", e => { if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) $("ask-form").requestSubmit(); });
    ["atlas-q", "atlas-domain", "atlas-target", "atlas-priority", "atlas-measurable"].forEach(id =>
      $(id).addEventListener(id === "atlas-q" ? "input" : "change", () => { clearTimeout(atlasTimer); atlasTimer = setTimeout(loadAtlas, 250); }));
    $("drawer-close").addEventListener("click", closeDrawer);
    document.addEventListener("keydown", e => { if (e.key === "Escape") closeDrawer(); });
    $("tower-target").addEventListener("change", loadTowers);
    $("whatif-form").addEventListener("submit", e => { e.preventDefault(); runWhatIf(); });
    $("wi-reset").addEventListener("click", () => sliders().forEach(s => { s.value = 0; s.dispatchEvent(new Event("input")); }));
    $("sc-run").addEventListener("click", runScenario);
    $("memory-form").addEventListener("submit", e => { e.preventDefault(); searchMemory(); });
    $("mem-build").addEventListener("click", buildMemory);
    $("data-validation").addEventListener("click", () => dataView("validation"));
    $("data-profile").addEventListener("click", () => dataView("profile"));
    $("data-draft").addEventListener("click", () => dataView("draft"));
    $("theme").addEventListener("click", theme);
    initSliders();
    try {
      const [meta, health, stats] = await Promise.all([api("/api/meta"), api("/api/health"), api("/api/catalogue/stats")]);
      state.meta = meta;
      stats.domains.forEach(d => { state.domains[d.key] = d; $("atlas-domain").appendChild(h("option", { value: d.key, text: `${d.name} (${d.n_factors})` })); });
      $("rail-stats").textContent = `${stats.n_factors} factors · ${stats.n_edges} causal links · ${stats.n_measurable} measured in our data`;
      meta.projects.forEach(p => $("project").appendChild(h("option", { value: p.id, text: `${p.id}${p.status === "live" ? " (live)" : ""}` })));
      state.project = meta.default_project;
      $("project").value = state.project;
      fillTowers();
      const p = meta.projects.find(x => x.id === state.project);
      $("datadate").textContent = p && p.data_date ? `data ${p.data_date}` : "";
      const chip = $("mode");
      chip.textContent = health.mode === "ai" ? `AI · ${health.model}` : "Offline agents";
      chip.classList.toggle("ai", health.mode === "ai");
      if (health.warning) toast(health.warning);
    } catch (err) { toast(`Could not load: ${err.message}`); }
    $("project").addEventListener("change", () => { state.project = $("project").value; fillTowers(); state.loaded.health = false;
      if (document.querySelector("#view-health.active")) { state.loaded.health = true; loadHealth(); } });
    $("tower").addEventListener("change", () => { state.tower = $("tower").value || null; });
  }
  document.addEventListener("DOMContentLoaded", boot);
})();
