/* Precision Intelligence web UI. Plain JavaScript: no build step, no libraries, no network calls except to this API.
 *
 * How it works, in plain words:
 * - Every number on the page comes from an API response. The page only formats raw values for display (crore/lakh
 *   rupees and percentages, with the same rules as pi_mvp/fmt.py); it never computes a figure of its own.
 * - Tool outputs share one shape (headline, summary, tables, data, evidence, caveats), so a single renderer draws
 *   them all. Anything else (ontology profile, memory build) goes through a generic object renderer.
 * - Text from the server is inserted with textContent or through the small Markdown renderer below, which builds
 *   DOM nodes and never uses innerHTML, so an answer cannot inject markup or scripts.
 */
"use strict";

(() => {
  // ------------------------------------------------------------------------------------------------ constants
  const KIND_LABELS = {
    "steel-spike": "Steel price spike",
    "slab-cycle-slip": "Slab cycle slip",
    "sales-slowdown": "Sales slowdown",
  };
  const TOOL_LABELS = {
    list_projects: "Portfolio",
    loss_outlook: "Loss outlook",
    delivery_outlook: "Delivery outlook",
    run_scenario: "Scenario",
    find_similar_cases: "Similar cases",
    sales_diagnosis: "Sales diagnosis",
    search_memory: "Memory search",
  };
  const ASK_EXAMPLES = [
    "What happens to {pid}'s material cost if a war pushes oil up 30%?",
    "Will {pid} hand over on time, and what would help?",
    "Which budget heads will overrun on {pid}?",
    "Why is tower T3 on {pid} selling slowly?",
    "Has a steel price spike happened before, and what worked?",
    "What lessons do we have on slab cycle delays?",
  ];
  const SCENARIO_EXAMPLES = [
    "A war pushes Brent up 40% from Jan 2027 for 6 months",
    "Oil up 25% and steel inputs up 20% from 2027-03, holding for 9 months",
    "Brent falls 20% from 2027-02 for 4 months",
  ];
  // Headline cards per tool: [label, path in data, format]. A card is skipped when its value is missing.
  const KPIS = {
    loss_outlook: [
      ["Budget", "budget", "inr"],
      ["Forecast final cost (P50)", "eac.p50", "inr"],
      ["Forecast loss (P50)", "forecast_loss", "inr"],
      ["Chance of a loss", "p_loss", "pct"],
    ],
    delivery_outlook: [
      ["P50 handover", "p50_finish", "text"],
      ["P80 handover", "p80_finish", "text"],
      ["Chance on time", "p_on_time", "pct"],
      ["Days late at P50", "days_late_p50", "days"],
    ],
    run_scenario: [
      ["Cost impact (P50)", "totals.p50", "inr"],
      ["Cost impact (P90)", "totals.p90", "inr"],
      ["Share of remaining spend", "share_of_remaining", "pct"],
      ["Remaining material spend", "remaining_spend", "inr"],
    ],
    sales_diagnosis: [
      ["Observed pace ratio", "gap.observed_ratio", "times"],
      ["Explained by attributes", "gap.explained_factor", "times"],
      ["Unexplained factor", "gap.unexplained_factor", "times"],
      ["Price change to restore pace", "recommendations.price_change_to_restore", "signedPct"],
    ],
    find_similar_cases: [
      ["Close past cases", "repeated.cases", "int"],
      ["Search error reduction", "validation.improvement_profile", "pct"],
    ],
  };
  const QUANTILE_LABELS = { totals: "Cost impact on remaining materials", eac: "Forecast final cost (EAC)" };
  const QUANTILE_PRIORITY = ["total", "eac", "loss", "impact", "cost"];
  const HISTORY_TURNS = 4;
  const MONTH_RE = /^\d{4}-(0[1-9]|1[0-2])$/;

  const state = { meta: null, project: null, tab: "ask", loaded: {}, history: [], conversationId: null, portfolioLoaded: false };
  let requestCounter = 0;

  // ------------------------------------------------------------------------------------------------ DOM helpers
  const $ = (id) => document.getElementById(id);

  function append(node, children) {
    for (const child of children.flat(Infinity)) {
      if (child === undefined || child === null || child === false) continue;
      node.append(child instanceof Node ? child : String(child));
    }
    return node;
  }

  function el(tag, attrs, ...children) {
    const node = document.createElement(tag);
    for (const [key, value] of Object.entries(attrs || {})) {
      if (value === undefined || value === null || value === false) continue;
      if (key === "class") node.className = value;
      else if (key === "text") node.textContent = String(value);
      else if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
      else node.setAttribute(key, value === true ? "" : String(value));
    }
    return append(node, children);
  }

  function loading(message) {
    return el("div", { class: "loading", role: "status" }, el("span", { class: "spinner", "aria-hidden": "true" }), message);
  }

  function errorBox(message) {
    return el("div", { class: "error-box", role: "alert", text: message });
  }

  function setBusy(button, busy) {
    if (button) button.disabled = busy;
  }

  // ------------------------------------------------------------------------------------------------ formatting
  function inr(x, digits = 2) {
    if (typeof x !== "number" || !Number.isFinite(x)) return "n/a";
    const sign = x < 0 ? "-" : "";
    const a = Math.abs(x);
    if (a >= 1e7) return `${sign}₹${(a / 1e7).toFixed(digits)} Cr`;
    if (a >= 1e5) return `${sign}₹${(a / 1e5).toFixed(digits >= 1 ? 1 : 0)} L`;
    return `${sign}₹${Math.round(a).toLocaleString("en-IN")}`;
  }

  function pct(x, digits = 1) {
    return typeof x === "number" && Number.isFinite(x) ? `${(x * 100).toFixed(digits)}%` : "n/a";
  }

  function formatValue(value, kind) {
    if (typeof value !== "number") return String(value);
    switch (kind) {
      case "inr": return inr(value);
      case "pct": return pct(value);
      case "signedPct": return `${value > 0 ? "+" : ""}${pct(value)}`;
      case "times": return `×${value.toFixed(2)}`;
      case "days": return `${value} day${value === 1 ? "" : "s"}`;
      case "int": return value.toLocaleString("en-IN");
      default: return String(value);
    }
  }

  function signed(value, unit) {
    return `${value > 0 ? "+" : ""}${value}${unit}`;
  }

  function months(value) {
    return `${value} month${Number(value) === 1 ? "" : "s"}`;
  }

  function humanize(key) {
    const text = String(key).replace(/_/g, " ").trim();
    return /^(eac|id|fk|sql|pid)$/i.test(text) ? text.toUpperCase() : text.charAt(0).toUpperCase() + text.slice(1);
  }

  function getPath(obj, path) {
    return path.split(".").reduce((acc, key) => (acc && typeof acc === "object" ? acc[key] : undefined), obj);
  }

  function isScalar(v) {
    return v === null || ["string", "number", "boolean"].includes(typeof v);
  }

  function cellText(v) {
    if (v === null || v === undefined || v === "") return "—";
    if (typeof v === "number") return Number.isInteger(v) ? v.toLocaleString("en-IN") : String(Number(v.toFixed(4)));
    if (typeof v === "boolean") return v ? "yes" : "no";
    if (Array.isArray(v)) return v.map(cellText).join(", ");
    if (typeof v === "object") return Object.entries(v).map(([k, x]) => `${k}: ${cellText(x)}`).join("; ");
    return String(v);
  }

  const NUMERIC_RE = /^[-+−]?(?:₹)?[\d,]*\.?\d+(?:\s?(?:%|Cr|L|days?))?$|^×[\d.]+$/;
  function isNumeric(v) {
    return typeof v === "number" || (typeof v === "string" && NUMERIC_RE.test(v.trim()));
  }

  // ------------------------------------------------------------------------------------------------ HTTP
  async function api(path, options = {}) {
    const { method, body } = options;
    const init = { method: method || (body === undefined ? "GET" : "POST"), headers: { Accept: "application/json" } };
    if (body !== undefined) {
      init.headers["Content-Type"] = "application/json";
      init.body = JSON.stringify(body);
    }
    let response;
    try {
      response = await fetch(path, init);
    } catch {
      throw new Error("Cannot reach the server. Check that it is still running.");
    }
    let data = null;
    try {
      data = await response.json();
    } catch {
      data = null;
    }
    if (!response.ok) throw new Error((data && data.error) || `Request failed (HTTP ${response.status}).`);
    return data;
  }

  /** Show a spinner in `container`, run `fetcher`, then render. A newer request on the same container wins. */
  async function load(container, message, fetcher, render, button) {
    const token = String(++requestCounter);
    container.dataset.request = token;
    container.replaceChildren(loading(message));
    container.setAttribute("aria-busy", "true");
    setBusy(button, true);
    try {
      const result = await fetcher();
      if (container.dataset.request === token) container.replaceChildren(...[render(result)].flat());
      return result;
    } catch (err) {
      if (container.dataset.request === token) container.replaceChildren(errorBox(err.message));
      return null;
    } finally {
      if (container.dataset.request === token) container.removeAttribute("aria-busy");
      setBusy(button, false);
    }
  }

  // ------------------------------------------------------------------------------------------------ Markdown
  const INLINE_RE = /(`[^`]+`)|(\*\*[^*]+?\*\*)|(__[^_]+?__)|(\*[^*\s][^*]*?\*)/g;

  function inline(text) {
    const source = String(text).replace(/\[([^\]]+)\]\([^)]*\)/g, "$1");     // links render as their text
    const frag = document.createDocumentFragment();
    let last = 0;
    for (const m of source.matchAll(INLINE_RE)) {
      if (m.index > last) frag.append(source.slice(last, m.index));
      const token = m[0];
      if (m[1]) frag.append(el("code", { text: token.slice(1, -1) }));
      else if (m[2] || m[3]) frag.append(el("strong", {}, inline(token.slice(2, -2))));
      else frag.append(el("em", {}, inline(token.slice(1, -1))));
      last = m.index + token.length;
    }
    if (last < source.length) frag.append(source.slice(last));
    return frag;
  }

  const TABLE_SEP_RE = /^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$/;
  const LIST_RE = /^(\s*)([-*+]|\d+[.)])\s+(.*)$/;

  function splitRow(line) {
    let text = line.trim();
    if (text.startsWith("|")) text = text.slice(1);
    if (text.endsWith("|")) text = text.slice(0, -1);
    return text.split("|").map((cell) => cell.trim());
  }

  function parseTable(lines, start) {
    const head = splitRow(lines[start]);
    const rightAligned = splitRow(lines[start + 1]).map((c) => c.endsWith(":"));
    let i = start + 2;
    const rows = [];
    while (i < lines.length && lines[i].includes("|") && lines[i].trim()) rows.push(splitRow(lines[i++]));
    const numeric = head.map((_, c) => rightAligned[c] || (rows.length > 0 && rows.every((r) => !r[c] || isNumeric(r[c].replace(/\*/g, "")))));
    const table = el("table", {},
      el("thead", {}, el("tr", {}, head.map((h, c) => el("th", { scope: "col", class: numeric[c] ? "num" : null }, inline(h))))),
      el("tbody", {}, rows.map((r) => el("tr", {}, head.map((_, c) => el("td", { class: numeric[c] ? "num" : null }, inline(r[c] || "")))))));
    return { node: el("div", { class: "table-wrap", tabindex: "0", role: "region", "aria-label": "Table" }, table), next: i };
  }

  function parseList(lines, start) {
    const items = [];
    let i = start;
    while (i < lines.length) {
      const m = LIST_RE.exec(lines[i]);
      if (m) {
        items.push({ indent: m[1].length, ordered: /\d/.test(m[2]), text: m[3] });
      } else if (items.length && /^\s{2,}\S/.test(lines[i])) {
        items[items.length - 1].text += ` ${lines[i].trim()}`;
      } else {
        break;
      }
      i += 1;
    }
    const top = el(items[0].ordered ? "ol" : "ul");
    const base = items[0].indent;
    let lastItem = null;
    let sub = null;
    for (const item of items) {
      const li = el("li", {}, inline(item.text));
      if (item.indent > base && lastItem) {
        if (!sub) {
          sub = el(item.ordered ? "ol" : "ul");
          lastItem.append(sub);
        }
        sub.append(li);
      } else {
        top.append(li);
        lastItem = li;
        sub = null;
      }
    }
    return { node: top, next: i };
  }

  /** Headings, paragraphs, lists (two levels), pipe tables, block quotes, rules, code fences, bold/italic/code. */
  function renderMarkdown(markdown) {
    const root = el("div", { class: "md" });
    const lines = String(markdown || "").replace(/\r\n?/g, "\n").split("\n");
    let paragraph = [];
    const flush = () => {
      if (paragraph.length) root.append(el("p", {}, inline(paragraph.join(" "))));
      paragraph = [];
    };
    let i = 0;
    while (i < lines.length) {
      const line = lines[i];
      let m;
      if (!line.trim()) {
        flush();
        i += 1;
      } else if (line.trim().startsWith("```")) {
        flush();
        const buffer = [];
        i += 1;
        while (i < lines.length && !lines[i].trim().startsWith("```")) buffer.push(lines[i++]);
        root.append(el("pre", { text: buffer.join("\n") }));
        i += 1;
      } else if ((m = /^(#{1,6})\s+(.*?)\s*#*\s*$/.exec(line))) {
        flush();
        root.append(el(`h${Math.min(6, m[1].length + 2)}`, {}, inline(m[2])));
        i += 1;
      } else if (/^\s*([-*_])(\s*\1){2,}\s*$/.test(line)) {
        flush();
        root.append(el("hr"));
        i += 1;
      } else if (line.includes("|") && i + 1 < lines.length && TABLE_SEP_RE.test(lines[i + 1])) {
        flush();
        const table = parseTable(lines, i);
        root.append(table.node);
        i = table.next;
      } else if (LIST_RE.test(line)) {
        flush();
        const list = parseList(lines, i);
        root.append(list.node);
        i = list.next;
      } else if (/^\s*>/.test(line)) {
        flush();
        const quote = [];
        while (i < lines.length && /^\s*>/.test(lines[i])) quote.push(lines[i++].replace(/^\s*>\s?/, ""));
        root.append(el("blockquote", {}, inline(quote.join(" "))));
      } else {
        paragraph.push(line.trim());
        i += 1;
      }
    }
    flush();
    return root;
  }

  // ------------------------------------------------------------------------------------------------ result rendering
  function renderTable(table, highlight) {
    const rows = table.rows || [];
    const columns = table.columns && table.columns.length ? table.columns : (rows[0] || []).map((_, i) => `Column ${i + 1}`);
    const numeric = columns.map((_, c) => rows.length > 0 && rows.every((r) => r[c] === null || r[c] === undefined || isNumeric(r[c])));
    const node = el("table", {},
      table.title ? el("caption", { text: table.title }) : null,
      el("thead", {}, el("tr", {}, columns.map((col, c) => el("th", { scope: "col", class: numeric[c] ? "num" : null, text: col })))),
      el("tbody", {}, rows.map((r) => el("tr", {}, columns.map((_, c) => el("td", { class: numeric[c] ? "num" : null, text: cellText(r[c]) }))))));
    return el("div", {
      class: highlight ? "table-wrap highlight" : "table-wrap",
      tabindex: "0", role: "region", "aria-label": table.title || "Table",
    }, node);
  }

  function kpiCard(label, value) {
    return el("div", { class: "kpi" }, el("div", { class: "kpi-label", text: label }), el("div", { class: "kpi-value", text: value }));
  }

  function kpiCards(out) {
    const cards = (KPIS[out.tool] || [])
      .map(([label, path, kind]) => {
        const value = getPath(out.data, path);
        return value === undefined || value === null ? null : kpiCard(label, formatValue(value, kind));
      })
      .filter(Boolean);
    return cards.length ? el("div", { class: "kpi-grid" }, cards) : null;
  }

  const QUANTILE_KEY_RE = /^(.*?)[_ ]?p(10|50|90)$/i;

  /** Objects (not arrays) inside `data` that carry numeric p10, p50 and p90 values, e.g. data.totals or data.eac. */
  function findQuantiles(obj, path = [], depth = 0, found = []) {
    if (!obj || typeof obj !== "object" || Array.isArray(obj) || depth > 3) return found;
    const groups = {};
    for (const [key, value] of Object.entries(obj)) {
      const m = QUANTILE_KEY_RE.exec(key);
      if (m && typeof value === "number" && Number.isFinite(value)) {
        groups[m[1]] = groups[m[1]] || {};
        groups[m[1]][`p${m[2]}`] = value;
      }
    }
    for (const [prefix, g] of Object.entries(groups)) {
      if ("p10" in g && "p50" in g && "p90" in g) found.push({ path: [...path, prefix].filter(Boolean), ...g });
    }
    for (const [key, value] of Object.entries(obj)) {
      if (value && typeof value === "object" && !Array.isArray(value)) findQuantiles(value, [...path, key], depth + 1, found);
    }
    return found;
  }

  function quantileRank(q) {
    const joined = q.path.join(" ").toLowerCase();
    const index = QUANTILE_PRIORITY.findIndex((word) => joined.includes(word));
    return index < 0 ? QUANTILE_PRIORITY.length : index;
  }

  function quantileBar(q, reference) {
    const money = Math.max(Math.abs(q.p10), Math.abs(q.p90)) >= 1000;
    const show = (v) => (money ? inr(v) : String(Number(v.toFixed(3))));
    const values = [q.p10, q.p50, q.p90].concat(reference ? [reference.value] : []);
    let lo = Math.min(...values);
    let hi = Math.max(...values);
    if (lo > 0 && lo < (hi - lo) * 2) lo = 0;                // anchor wide positive ranges at zero
    const pad = (hi - lo) * 0.06 || Math.abs(hi) * 0.05 || 1;
    lo -= lo === 0 ? 0 : pad;
    hi += pad;
    const at = (v) => `${((v - lo) / (hi - lo)) * 100}%`;
    const track = el("div", {
      class: "qbar-track", role: "img",
      "aria-label": `P10 ${show(q.p10)}, P50 ${show(q.p50)}, P90 ${show(q.p90)}${reference ? `; ${reference.label} ${show(reference.value)}` : ""}`,
    });
    if (lo < 0 && hi > 0) {
      const zero = el("div", { class: "qbar-zero" });
      zero.style.left = at(0);
      track.append(zero);
    }
    const band = el("div", { class: "qbar-band" });
    band.style.left = at(q.p10);
    band.style.width = `${((q.p90 - q.p10) / (hi - lo)) * 100}%`;
    const mark = el("div", { class: "qbar-mark" });
    mark.style.left = at(q.p50);
    track.append(band, mark);
    if (reference) {
      const ref = el("div", { class: "qbar-ref" });
      ref.style.left = at(reference.value);
      track.append(ref);
    }
    const label = QUANTILE_LABELS[q.path[q.path.length - 1]] || humanize(q.path.join(" ") || "Range");
    return el("div", { class: "qbar" },
      el("div", { class: "qbar-title", text: `${label}: P10 / P50 / P90` }),
      track,
      el("div", { class: "qbar-legend" },
        el("span", {}, "P10 ", el("strong", { text: show(q.p10) })),
        el("span", {}, "P50 ", el("strong", { text: show(q.p50) })),
        el("span", {}, "P90 ", el("strong", { text: show(q.p90) })),
        reference ? el("span", { class: "ref" }, `${reference.label} `, el("strong", { text: show(reference.value) })) : null));
  }

  function quantileSection(out) {
    const found = findQuantiles(out.data).sort((a, b) => quantileRank(a) - quantileRank(b));
    if (!found.length) return null;
    const best = found[0];
    const budget = out.data && typeof out.data.budget === "number" && best.path.includes("eac")
      ? { label: "Budget", value: out.data.budget } : null;
    return quantileBar(best, budget);
  }

  function listOf(items) {
    return el("ul", { class: "list" }, items.map((item) => el("li", { text: isScalar(item) ? cellText(item) : JSON.stringify(item) })));
  }

  function requestCard(request) {
    const spec = request.spec || {};
    const rows = [
      ["Project", spec.project_id],
      ["Brent change", spec.brent_change_pct !== undefined ? signed(spec.brent_change_pct, "%") : undefined],
      ["Steel inputs change", spec.steel_inputs_change_pct !== undefined ? signed(spec.steel_inputs_change_pct, "%") : undefined],
      ["Starts", spec.start_month],
      ["Holds for", spec.hold_months !== undefined ? months(spec.hold_months) : undefined],
      ["Fades over", spec.fade_months !== undefined ? months(spec.fade_months) : undefined],
    ].filter(([, v]) => v !== undefined && v !== null);
    const how = { llm: "AI parser", rules: "rule-based parser", form: "the form" }[request.parsed_by] || request.parsed_by;
    const assumptions = request.assumptions;
    let assumptionNode = null;
    if (Array.isArray(assumptions) && assumptions.length) assumptionNode = listOf(assumptions);
    else if (assumptions && typeof assumptions === "object" && Object.keys(assumptions).length) assumptionNode = renderGeneric(assumptions, 1);
    else if (typeof assumptions === "string" && assumptions) assumptionNode = el("p", { text: assumptions });
    return el("article", { class: "card" },
      el("h3", { text: "Scenario used" }),
      el("p", { class: "muted", text: `Read by ${how}.` }),
      el("dl", { class: "kv" }, rows.flatMap(([k, v]) => [el("dt", { text: k }), el("dd", { text: String(v) })])),
      assumptionNode ? el("h4", { text: "Assumptions" }) : null,
      assumptionNode);
  }

  function notesCard(out) {
    const evidence = out.evidence || [];
    const caveats = out.caveats || [];
    return el("article", { class: "card" },
      evidence.length ? el("details", { class: "sub" }, el("summary", { text: `Method and evidence (${evidence.length})` }), listOf(evidence)) : null,
      caveats.length ? el("details", { class: "sub" }, el("summary", { text: `Caveats (${caveats.length})` }), listOf(caveats)) : null,
      out.data ? el("details", { class: "sub" }, el("summary", { text: "Structured data (JSON)" }), el("pre", { text: JSON.stringify(out.data, null, 2) })) : null);
  }

  /** Render one tool output in the common shape, or fall back to the generic renderer. Returns a list of nodes. */
  function renderResult(out) {
    if (!out || typeof out !== "object") return [el("p", { class: "empty", text: "No result." })];
    if (!("headline" in out)) return [genericCard("Result", out)];
    const head = el("article", { class: "card result-head" },
      el("div", { class: "badge-row" },
        el("span", { class: "badge neutral", text: TOOL_LABELS[out.tool] || out.tool || "Result" }),
        out.project_id ? el("span", { class: "badge", text: out.project_id }) : null),
      el("p", { class: "headline", text: out.headline || "" }),
      kpiCards(out),
      quantileSection(out),
      (out.summary || []).length ? el("ul", { class: "summary" }, out.summary.map((line) => el("li", { text: line }))) : null);
    const parts = [head];
    if (out.request) parts.push(requestCard(out.request));
    for (const table of out.tables || []) parts.push(renderTable(table, /lever/i.test(table.title || "")));
    if ((out.evidence || []).length || (out.caveats || []).length || out.data) parts.push(notesCard(out));
    return parts;
  }

  function objectsTable(rows) {
    const columns = [];
    for (const row of rows.slice(0, 50)) {
      for (const key of Object.keys(row)) if (!columns.includes(key) && columns.length < 10) columns.push(key);
    }
    return renderTable({ columns: columns.map(humanize), rows: rows.map((r) => columns.map((c) => r[c])) }, false);
  }

  function sizeNote(value) {
    if (Array.isArray(value)) return ` (${value.length})`;
    if (value && typeof value === "object") return ` (${Object.keys(value).length})`;
    return "";
  }

  const isRecord = (v) => Boolean(v) && typeof v === "object" && !Array.isArray(v);
  const hasNested = (row) => Object.values(row).some((v) => v && typeof v === "object" && !(Array.isArray(v) && v.every(isScalar)));

  function itemTitle(row, index) {
    const name = row.name || row.term || row.title || row.id || `Item ${index + 1}`;
    return typeof row.row_count === "number" ? `${name} (${row.row_count.toLocaleString("en-IN")} rows)` : String(name);
  }

  /** Any JSON value: objects become key/value lists and collapsible sections, flat records become a table, and
   *  records that hold further lists (e.g. a table with its columns) become one collapsible item each. */
  function renderGeneric(value, depth = 0) {
    if (value === null || value === undefined) return el("p", { class: "empty", text: "—" });
    if (Array.isArray(value)) {
      if (!value.length) return el("p", { class: "empty", text: "None." });
      if (value.every(isRecord) && value.some(hasNested) && depth < 3) {
        return el("div", {}, value.map((row, i) => el("details", { class: "sub" },
          el("summary", { text: itemTitle(row, i) }), renderGeneric(row, depth + 1))));
      }
      if (value.every(isRecord)) return objectsTable(value);
      return el("ul", { class: "list" }, value.map((v) => el("li", {}, isScalar(v) ? cellText(v) : renderGeneric(v, depth + 1))));
    }
    if (typeof value !== "object") return el("p", { text: cellText(value) });
    const entries = Object.entries(value);
    const flat = entries.filter(([, v]) => isScalar(v) || (Array.isArray(v) && v.every(isScalar)));
    const nested = entries.filter((entry) => !flat.includes(entry));
    const parts = [];
    if (flat.length) parts.push(el("dl", { class: "kv" }, flat.flatMap(([k, v]) => [el("dt", { text: humanize(k) }), el("dd", { text: cellText(v) })])));
    for (const [key, v] of nested) {
      const body = depth >= 3 ? el("pre", { text: JSON.stringify(v, null, 2) }) : renderGeneric(v, depth + 1);
      parts.push(el("details", { class: "sub", open: depth === 0 && nested.length <= 4 }, el("summary", { text: humanize(key) + sizeNote(v) }), body));
    }
    return el("div", { class: "generic" }, parts);
  }

  function genericCard(title, value, badges = []) {
    return el("article", { class: "card result-head" },
      el("div", { class: "badge-row" }, el("span", { class: "badge neutral", text: title }), badges),
      renderGeneric(value));
  }

  // ------------------------------------------------------------------------------------------------ status and projects
  function renderStatus(health) {
    const chip = $("status-chip");
    if (!health) {
      chip.className = "chip error";
      chip.textContent = "API unreachable";
      return;
    }
    const ai = health.mode === "ai";
    chip.className = ai ? "chip ai" : "chip offline";
    chip.textContent = ai ? `AI · ${health.model || health.model_main}` : "Offline";
    chip.title = health.warning || (ai
      ? "Questions are routed and explained by the AI model; every number still comes from the engines."
      : "Deterministic keyword router and template answers; no AI calls.");
  }

  function currentProject() {
    return (state.meta && state.meta.projects.find((p) => p.id === state.project)) || null;
  }

  function renderProjectSelect() {
    const select = $("project-select");
    const groups = [["live", "Live"], ["completed", "Completed"]];
    const known = new Set(groups.map(([s]) => s));
    const make = (p) => el("option", { value: p.id, text: p.name || p.id });
    select.replaceChildren(
      ...groups.map(([status, label]) => {
        const items = state.meta.projects.filter((p) => p.status === status);
        return items.length ? el("optgroup", { label }, items.map(make)) : null;
      }).filter(Boolean),
      ...state.meta.projects.filter((p) => !known.has(p.status)).map(make));
    select.value = state.project;
  }

  function renderProjectStrip() {
    const p = currentProject();
    const cards = $("project-cards");
    if (!p) {
      cards.replaceChildren();
      $("project-note").textContent = "";
      return;
    }
    $("project-note").textContent = p.status === "live"
      ? `${p.name}: live, data as of ${p.data_date}.`
      : `${p.name}: completed project, part of the history the engines learn from.`;
    cards.replaceChildren(
      kpiCard("Status", p.status === "live" ? "Live" : "Completed"),
      kpiCard("Budget", inr(p.budget)),
      kpiCard("Start", p.start_date || "—"),
      p.status === "live" ? kpiCard("Data date", p.data_date || "—") : kpiCard("Handed over", p.end_date || "—"),
      kpiCard("Target handover", p.target_handover || "—"),
      kpiCard("Towers", (p.towers || []).join(", ") || "—"));
  }

  function renderTowerOptions() {
    const p = currentProject();
    const towers = (p && p.towers) || [];
    $("sales-tower").replaceChildren(
      el("option", { value: "", text: "All towers (diagnose the slowest)" }),
      ...towers.map((t) => el("option", { value: t, text: t })));
  }

  function renderExamples() {
    const pid = state.project || "P15";
    $("ask-examples").replaceChildren(...ASK_EXAMPLES.map((template) => {
      const question = template.replace("{pid}", pid);
      return el("button", { type: "button", class: "chip-btn", text: question, onclick: () => askQuestion(question) });
    }));
  }

  function setProject(pid) {
    state.project = pid;
    state.loaded = {};
    for (const id of ["sales-result", "cases-result", "scn-result"]) $(id).replaceChildren();
    renderProjectStrip();
    renderTowerOptions();
    renderExamples();
    showTabContent(state.tab);
  }

  // ------------------------------------------------------------------------------------------------ Ask
  function groundedBadge(res) {
    if (res.grounded === true) {
      return el("span", { class: "badge ok", title: "Every number in the answer was found in a tool output.", text: "Grounded ✓" });
    }
    if (res.grounded === false) {
      const n = (res.ungrounded || []).length + (res.wrong_direction || []).length + (res.mislabelled || []).length;
      return el("span", { class: "badge warn", title: "Some numbers were not found in any tool output.", text: `Ungrounded ⚠${n ? ` (${n})` : ""}` });
    }
    return null;
  }

  function traceSection(res) {
    const trace = res.tool_trace || [];
    if (!trace.length) return null;
    const outputs = res.tool_outputs || [];
    const aligned = outputs.length === trace.length;
    const items = trace.map((step, i) => el("li", {},
      el("code", { text: step.tool || "tool" }),
      el("code", { class: "trace-args", text: JSON.stringify(step.arguments || {}) }),
      step.headline ? el("p", { text: step.headline }) : null,
      step.error ? el("p", { class: "trace-error", text: `Error: ${step.error}` }) : null,
      aligned && outputs[i] && outputs[i].headline
        ? el("details", { class: "sub" }, el("summary", { text: "Show this tool's output" }), el("div", { class: "result" }, renderResult(outputs[i])))
        : null));
    return el("details", { class: "trace sub" },
      el("summary", { text: `Tool trace (${trace.length} call${trace.length === 1 ? "" : "s"})` }),
      el("ol", { class: "trace-list" }, items));
  }

  function renderAnswer(res) {
    const ai = res.mode === "llm" || res.mode === "ai";
    const fallback = res.mode === "offline-fallback";
    const ungrounded = res.ungrounded || [];
    const wrongDirection = res.wrong_direction || [];
    const mislabelled = res.mislabelled || [];
    const chip = ai
      ? el("span", { class: "chip ai", text: `AI · ${res.model || "model"}` })
      : fallback
        ? el("span", { class: "chip offline", title: res.fallback || "", text: "Composed from tool outputs (AI reply incomplete)" })
        : el("span", { class: "chip offline", text: "Offline" });
    return [
      el("div", { class: "badge-row" }, chip, groundedBadge(res)),
      renderMarkdown(res.answer_md || "_No answer._"),
      ungrounded.length
        ? el("details", { class: "sub" }, el("summary", { text: `Numbers not found in tool outputs (${ungrounded.length})` }), listOf(ungrounded))
        : null,
      wrongDirection.length
        ? el("details", { class: "sub" }, el("summary", { text: `Numbers with the opposite meaning to the tools (${wrongDirection.length})` }), listOf(wrongDirection))
        : null,
      mislabelled.length
        ? el("details", { class: "sub" }, el("summary", { text: `Counts tied to the wrong case kind (${mislabelled.length})` }), listOf(mislabelled))
        : null,
      traceSection(res),
    ].filter(Boolean);
  }

  async function askQuestion(text) {
    const input = $("ask-input");
    const question = String(text || "").trim();
    if (!question) {
      input.focus();
      return;
    }
    input.value = question;
    const answer = el("div", { class: "card answer" });
    const exchange = el("article", { class: "exchange" }, el("div", { class: "question", text: question }), answer);
    $("ask-thread").append(exchange);
    exchange.scrollIntoView({ block: "nearest", behavior: "smooth" });
    const history = state.history.slice(-HISTORY_TURNS);
    const body = { question, history };
    if (state.conversationId) body.conversation_id = state.conversationId;
    const res = await load(answer, "Working on it…", () => api("/api/ask", { body }), renderAnswer, $("ask-submit"));
    if (res) {
      if (res.conversation_id) state.conversationId = res.conversation_id;
      state.history.push({ role: "user", content: question }, { role: "assistant", content: String(res.answer_md || "").slice(0, 4000) });
      input.value = "";
    }
  }

  // ------------------------------------------------------------------------------------------------ Scenario lab
  const SLIDERS = [
    ["scn-brent", (v) => signed(v, "%")],
    ["scn-steel", (v) => signed(v, "%")],
    ["scn-hold", months],
    ["scn-fade", months],
  ];

  function syncOutputs() {
    for (const [id, format] of SLIDERS) $(`${id}-out`).textContent = format(Number($(id).value));
  }

  function syncSliders(spec) {
    if (!spec) return;
    const fields = { "scn-brent": "brent_change_pct", "scn-steel": "steel_inputs_change_pct", "scn-hold": "hold_months", "scn-fade": "fade_months" };
    for (const [id, key] of Object.entries(fields)) if (typeof spec[key] === "number") $(id).value = String(spec[key]);
    if (spec.start_month) $("scn-start").value = spec.start_month;
    syncOutputs();
  }

  function runScenario(body, button) {
    return load($("scn-result"), "Simulating 4,000 price paths…", () => api("/api/scenario", { body }), (res) => {
      syncSliders(res.request && res.request.spec);
      return renderResult(res);
    }, button);
  }

  function scenarioFromSliders(event) {
    event.preventDefault();
    const start = $("scn-start").value.trim() || "2027-01";
    if (!MONTH_RE.test(start)) {
      $("scn-result").replaceChildren(errorBox("Enter the start month as YYYY-MM, for example 2027-01."));
      return;
    }
    runScenario({
      project_id: state.project,
      brent_change_pct: Number($("scn-brent").value),
      steel_inputs_change_pct: Number($("scn-steel").value),
      start_month: start,
      hold_months: Number($("scn-hold").value),
      fade_months: Number($("scn-fade").value),
    }, event.submitter);
  }

  function scenarioFromText(event) {
    event.preventDefault();
    const text = $("scn-text").value.trim();
    if (!text) {
      $("scn-text").focus();
      return;
    }
    runScenario({ text }, event.submitter);
  }

  // ------------------------------------------------------------------------------------------------ other tabs
  function findCases(event) {
    event.preventDefault();
    const params = new URLSearchParams({ kind: $("cases-kind").value });
    if (state.project) params.set("project_id", state.project);
    // "what are you seeing": percentages typed by the user, sent as the fractions the case base uses
    for (const [id, feature] of [["cases-steel", "steel_3m"], ["cases-brent", "brent_3m"], ["cases-sales", "sales_vs_plan"]]) {
      const raw = $(id).value.trim();
      if (raw !== "" && Number.isFinite(Number(raw))) params.set(feature, String(Number(raw) / 100));
    }
    if ($("cases-monsoon").value !== "") params.set("monsoon", $("cases-monsoon").value);
    load($("cases-result"), "Searching past situations…", () => api(`/api/cases?${params}`), renderResult, event.submitter);
  }

  function searchMemory(event) {
    event.preventDefault();
    const q = $("mem-q").value.trim();
    if (!q) {
      $("mem-q").focus();
      return;
    }
    const params = new URLSearchParams({ q });
    if ($("mem-kind").value) params.set("kind", $("mem-kind").value);
    load($("mem-result"), "Searching the memory…", () => api(`/api/memory/search?${params}`), renderResult, event.submitter);
  }

  function buildMemory(event) {
    load($("mem-result"), "Rebuilding the memory from cases and decisions…", () => api("/api/memory/build", { method: "POST" }),
      (res) => genericCard("Memory rebuilt", res), event.currentTarget);
  }

  function diagnoseSales(event) {
    event.preventDefault();
    const params = new URLSearchParams();
    if ($("sales-tower").value) params.set("tower", $("sales-tower").value);
    if ($("sales-typology").value) params.set("typology", $("sales-typology").value);
    const query = params.toString() ? `?${params}` : "";
    load($("sales-result"), "Fitting the time-to-sale model…", () => api(`/api/sales/${encodeURIComponent(state.project)}${query}`),
      renderResult, event.submitter);
  }

  function loadOutlook(kind, button) {
    const pid = state.project;
    if (!pid) return;
    state.loaded[kind] = pid;
    const message = kind === "loss" ? "Forecasting final cost by head…" : "Simulating 2,000 schedules…";
    load($(`${kind}-result`), message, () => api(`/api/${kind}/${encodeURIComponent(pid)}`), renderResult, button);
  }

  function profileSchema(event) {
    load($("onto-result"), "Profiling tables and columns…", () => api("/api/ontology/profile"),
      (res) => genericCard("Schema profile", res), event.currentTarget);
  }

  function draftOntology(event) {
    load($("onto-result"), "Drafting the semantic layer…", () => api("/api/ontology/draft", { method: "POST" }), (res) => {
      const badges = [
        res.status ? el("span", { class: "badge warn", text: `Status: ${res.status}` }) : null,
        res.certification ? el("span", { class: "badge", text: `Certification: ${res.certification}` }) : null,
      ];
      return genericCard("Semantic layer", res, badges);
    }, event.currentTarget);
  }

  function loadPortfolio() {
    if (state.portfolioLoaded) return;
    state.portfolioLoaded = true;
    load($("portfolio-body"), "Loading the portfolio…", () => api("/api/projects"), renderResult).then((res) => {
      if (!res) state.portfolioLoaded = false;
    });
  }

  // ------------------------------------------------------------------------------------------------ tabs
  const tabs = () => Array.from(document.querySelectorAll('[role="tab"]'));

  function showTabContent(name) {
    if ((name === "loss" || name === "delivery") && state.loaded[name] !== state.project) loadOutlook(name);
  }

  function selectTab(name, focus) {
    const all = tabs();
    const target = all.find((t) => t.dataset.tab === name) || all[0];
    for (const tab of all) {
      const on = tab === target;
      tab.setAttribute("aria-selected", String(on));
      tab.tabIndex = on ? 0 : -1;
      $(tab.getAttribute("aria-controls")).hidden = !on;
    }
    state.tab = target.dataset.tab;
    if (focus) target.focus();
    if (window.location.hash !== `#${state.tab}`) window.history.replaceState(null, "", `#${state.tab}`);
    if (state.meta) showTabContent(state.tab);
  }

  function onTabKey(event) {
    const all = tabs();
    const index = all.indexOf(event.currentTarget);
    const moves = { ArrowDown: 1, ArrowRight: 1, ArrowUp: -1, ArrowLeft: -1 };
    let next = null;
    if (event.key in moves) next = all[(index + moves[event.key] + all.length) % all.length];
    else if (event.key === "Home") next = all[0];
    else if (event.key === "End") next = all[all.length - 1];
    if (next) {
      event.preventDefault();
      selectTab(next.dataset.tab, true);
    }
  }

  function watchOrientation() {
    const narrow = window.matchMedia("(max-width: 860px)");
    const apply = () => document.querySelector(".tabs").setAttribute("aria-orientation", narrow.matches ? "horizontal" : "vertical");
    narrow.addEventListener("change", apply);
    apply();
  }

  // ------------------------------------------------------------------------------------------------ start-up
  function wireEvents() {
    for (const tab of tabs()) {
      tab.addEventListener("click", () => selectTab(tab.dataset.tab, false));
      tab.addEventListener("keydown", onTabKey);
    }
    window.addEventListener("hashchange", () => selectTab(window.location.hash.slice(1), false));
    $("project-select").addEventListener("change", (e) => setProject(e.target.value));
    $("ask-form").addEventListener("submit", (e) => {
      e.preventDefault();
      askQuestion($("ask-input").value);
    });
    $("ask-input").addEventListener("keydown", (e) => {
      if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) {
        e.preventDefault();
        askQuestion($("ask-input").value);
      }
    });
    $("ask-clear").addEventListener("click", () => {
      state.history = [];
      state.conversationId = null;
      $("ask-thread").replaceChildren();
      $("ask-input").focus();
    });
    $("portfolio").addEventListener("toggle", (e) => {
      if (e.target.open) loadPortfolio();
    });
    for (const [id] of SLIDERS) $(id).addEventListener("input", syncOutputs);
    $("scn-form").addEventListener("submit", scenarioFromSliders);
    $("scn-text-form").addEventListener("submit", scenarioFromText);
    $("scn-examples").replaceChildren(...SCENARIO_EXAMPLES.map((text) => el("button", {
      type: "button", class: "chip-btn", text,
      onclick: () => {
        $("scn-text").value = text;
        runScenario({ text });
      },
    })));
    $("cases-form").addEventListener("submit", findCases);
    $("mem-form").addEventListener("submit", searchMemory);
    $("mem-build").addEventListener("click", buildMemory);
    $("sales-form").addEventListener("submit", diagnoseSales);
    $("loss-refresh").addEventListener("click", (e) => loadOutlook("loss", e.currentTarget));
    $("delivery-refresh").addEventListener("click", (e) => loadOutlook("delivery", e.currentTarget));
    $("onto-profile").addEventListener("click", profileSchema);
    $("onto-draft").addEventListener("click", draftOntology);
  }

  function fillEnums(meta) {
    const kinds = meta.kinds || Object.keys(KIND_LABELS);
    $("cases-kind").replaceChildren(...kinds.map((k) => el("option", { value: k, text: KIND_LABELS[k] || k })));
    $("mem-kind").replaceChildren(el("option", { value: "", text: "Any kind" }),
      ...kinds.map((k) => el("option", { value: k, text: KIND_LABELS[k] || k })));
    $("sales-typology").replaceChildren(el("option", { value: "", text: "Any typology" }),
      ...(meta.typologies || []).map((t) => el("option", { value: t, text: t })));
  }

  async function start() {
    wireEvents();
    watchOrientation();
    syncOutputs();
    selectTab((window.location.hash || "#ask").slice(1), false);
    try {
      renderStatus(await api("/api/health"));
    } catch {
      renderStatus(null);
    }
    try {
      state.meta = await api("/api/meta");
    } catch (err) {
      $("project-cards").replaceChildren(errorBox(`Could not load projects: ${err.message}`));
      return;
    }
    fillEnums(state.meta);
    state.project = state.meta.default_project || (state.meta.projects[0] && state.meta.projects[0].id);
    renderProjectSelect();
    setProject(state.project);
  }

  document.addEventListener("DOMContentLoaded", start);
})();
