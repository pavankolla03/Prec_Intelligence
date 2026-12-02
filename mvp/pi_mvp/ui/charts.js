/* Hand-written SVG charts for the Precision Intelligence console. No libraries, no network.
   Every chart returns an <svg> element; colours come from CSS variables so light and dark themes both work. */
(function () {
  "use strict";
  const NS = "http://www.w3.org/2000/svg";

  function el(tag, attrs, text) {
    const n = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs || {})) n.setAttribute(k, String(v));
    if (text !== undefined) n.textContent = text;
    return n;
  }

  function svg(w, h, label) {
    const s = el("svg", { viewBox: `0 0 ${w} ${h}`, width: "100%", role: "img", "aria-label": label || "chart",
                          preserveAspectRatio: "xMinYMin meet", class: "chart" });
    if (label) s.appendChild(el("title", {}, label));
    return s;
  }

  const fmt = (v, d) => (v >= 0 ? "+" : "") + Number(v).toFixed(d === undefined ? 2 : d);

  /* Horizontal diverging bars around zero: rows [{label, value, lo, hi, color}] */
  function diverging(rows, opts) {
    opts = opts || {};
    const w = opts.width || 640, rowH = 26, labelW = opts.labelWidth || 230, pad = 12;
    const h = rows.length * rowH + 28;
    const s = svg(w, h, opts.label || "factor contributions");
    const max = Math.max(1e-9, ...rows.map(r => Math.max(Math.abs(r.value), Math.abs(r.lo || 0), Math.abs(r.hi || 0))));
    const x0 = labelW + (w - labelW - pad) / 2, half = (w - labelW - pad) / 2 - 40;
    const sx = v => x0 + (v / max) * half;
    s.appendChild(el("line", { x1: x0, x2: x0, y1: 4, y2: h - 20, class: "axis" }));
    rows.forEach((r, i) => {
      const y = 8 + i * rowH;
      s.appendChild(el("text", { x: labelW - 8, y: y + 14, "text-anchor": "end", class: "lbl" }, r.label));
      const a = sx(Math.min(0, r.value)), b = sx(Math.max(0, r.value));
      const bar = el("rect", { x: a, y: y + 3, width: Math.max(1, b - a), height: rowH - 10, rx: 3,
                               class: r.value >= 0 ? "pos" : "neg" });
      if (r.color) bar.setAttribute("style", `fill:${r.color}`);
      bar.appendChild(el("title", {}, `${r.label}: ${fmt(r.value, 3)}`));
      s.appendChild(bar);
      if (r.lo !== undefined && r.hi !== undefined && r.lo !== null) {
        s.appendChild(el("line", { x1: sx(r.lo), x2: sx(r.hi), y1: y + rowH / 2 - 2, y2: y + rowH / 2 - 2, class: "whisker" }));
      }
      s.appendChild(el("text", { x: r.value >= 0 ? b + 4 : a - 4, y: y + 14, "text-anchor": r.value >= 0 ? "start" : "end",
                                 class: "val" }, opts.valueText ? opts.valueText(r) : fmt(r.value, 2)));
    });
    s.appendChild(el("text", { x: x0, y: h - 4, "text-anchor": "middle", class: "muted" }, opts.axisLabel || "0"));
    return s;
  }

  /* Simple horizontal bars (all >= 0): rows [{label, value, color}] */
  function bars(rows, opts) {
    opts = opts || {};
    const w = opts.width || 520, rowH = 22, labelW = opts.labelWidth || 160;
    const s = svg(w, rows.length * rowH + 8, opts.label || "bars");
    const max = Math.max(1e-9, ...rows.map(r => r.value));
    rows.forEach((r, i) => {
      const y = 4 + i * rowH, bw = (r.value / max) * (w - labelW - 60);
      s.appendChild(el("text", { x: labelW - 8, y: y + 14, "text-anchor": "end", class: "lbl" }, r.label));
      const bar = el("rect", { x: labelW, y: y + 3, width: Math.max(1, bw), height: rowH - 8, rx: 3, class: "pos" });
      if (r.color) bar.setAttribute("style", `fill:${r.color}`);
      s.appendChild(bar);
      s.appendChild(el("text", { x: labelW + bw + 4, y: y + 14, class: "val" }, opts.valueText ? opts.valueText(r) : String(r.value)));
    });
    return s;
  }

  /* One P10-P50-P90 range bar on a symmetric scale. */
  function rangeBar(p10, p50, p90, opts) {
    opts = opts || {};
    const w = opts.width || 280, h = 34;
    const s = svg(w, h, opts.label || "range P10 to P90");
    const m = Math.max(1e-9, Math.abs(p10), Math.abs(p90), Math.abs(p50)) * 1.1;
    const sx = v => 8 + ((v + m) / (2 * m)) * (w - 16);
    s.appendChild(el("line", { x1: sx(0), x2: sx(0), y1: 4, y2: h - 4, class: "axis" }));
    s.appendChild(el("rect", { x: Math.min(sx(p10), sx(p90)), y: 11, width: Math.max(2, Math.abs(sx(p90) - sx(p10))),
                               height: 12, rx: 6, class: p50 >= 0 ? "band-pos" : "band-neg" }));
    s.appendChild(el("circle", { cx: sx(p50), cy: 17, r: 5, class: "dot" }));
    return s;
  }

  /* Sparkline of a series of numbers. */
  function sparkline(values, opts) {
    opts = opts || {};
    const w = opts.width || 120, h = opts.height || 28;
    const s = svg(w, h, opts.label || "trend");
    if (!values || values.length < 2) return s;
    const max = Math.max(...values), min = Math.min(...values), span = (max - min) || 1;
    const pts = values.map((v, i) => `${(i / (values.length - 1)) * (w - 4) + 2},${h - 3 - ((v - min) / span) * (h - 6)}`);
    s.appendChild(el("polyline", { points: pts.join(" "), class: "spark" }));
    return s;
  }

  /* Forest plot: rows [{label, est, lo, hi, prior}] on a shared scale with a zero line. */
  function forest(rows, opts) {
    opts = opts || {};
    const w = opts.width || 460, rowH = 26, labelW = opts.labelWidth || 170;
    const h = rows.length * rowH + 24;
    const s = svg(w, h, opts.label || "estimates with 95% intervals");
    const m = Math.max(1e-9, ...rows.flatMap(r => [Math.abs(r.lo), Math.abs(r.hi), Math.abs(r.prior || 0)])) * 1.15;
    const sx = v => labelW + ((v + m) / (2 * m)) * (w - labelW - 10);
    s.appendChild(el("line", { x1: sx(0), x2: sx(0), y1: 2, y2: h - 18, class: "axis" }));
    rows.forEach((r, i) => {
      const y = 6 + i * rowH + 10;
      s.appendChild(el("text", { x: labelW - 8, y: y + 4, "text-anchor": "end", class: "lbl" }, r.label));
      s.appendChild(el("line", { x1: sx(r.lo), x2: sx(r.hi), y1: y, y2: y, class: "ci" }));
      if (r.prior !== undefined && r.prior !== null) {
        s.appendChild(el("rect", { x: sx(r.prior) - 4, y: y - 4, width: 8, height: 8, class: "prior",
                                   transform: `rotate(45 ${sx(r.prior)} ${y})` }));
      }
      const dot = el("circle", { cx: sx(r.est), cy: y, r: 4.5, class: "dot" });
      dot.appendChild(el("title", {}, `${r.label}: ${fmt(r.est, 3)} (${fmt(r.lo, 3)} to ${fmt(r.hi, 3)})`));
      s.appendChild(dot);
    });
    s.appendChild(el("text", { x: sx(0), y: h - 4, "text-anchor": "middle", class: "muted" },
                     opts.axisLabel || "0 = no effect · ● our data · ◆ research prior"));
    return s;
  }

  /* Waterfall: parts [{label, value}] then a final "total" bar; values in log-rate units. */
  function waterfall(parts, total, opts) {
    opts = opts || {};
    const w = opts.width || 640, rowH = 24, labelW = opts.labelWidth || 220;
    const rows = parts.concat([{ label: opts.totalLabel || "Total gap", value: total, total: true }]);
    const h = rows.length * rowH + 20;
    const s = svg(w, h, opts.label || "attribution waterfall");
    let cum = 0, lo = 0, hi = 0;
    parts.forEach(p => { cum += p.value; lo = Math.min(lo, cum); hi = Math.max(hi, cum); });
    lo = Math.min(lo, total, 0); hi = Math.max(hi, total, 0);
    const m = Math.max(1e-9, hi - lo) * 1.1, sx = v => labelW + ((v - lo + m * 0.05) / m) * (w - labelW - 50);
    s.appendChild(el("line", { x1: sx(0), x2: sx(0), y1: 2, y2: h - 14, class: "axis" }));
    cum = 0;
    rows.forEach((r, i) => {
      const y = 4 + i * rowH;
      const start = r.total ? 0 : cum, end = r.total ? r.value : cum + r.value;
      s.appendChild(el("text", { x: labelW - 8, y: y + 15, "text-anchor": "end", class: r.total ? "lbl strong" : "lbl" }, r.label));
      const bar = el("rect", { x: Math.min(sx(start), sx(end)), y: y + 4, width: Math.max(1.5, Math.abs(sx(end) - sx(start))),
                               height: rowH - 9, rx: 2, class: r.total ? "total" : (r.value >= 0 ? "pos" : "neg") });
      bar.appendChild(el("title", {}, `${r.label}: ${fmt(r.value, 3)}`));
      s.appendChild(bar);
      s.appendChild(el("text", { x: Math.max(sx(start), sx(end)) + 4, y: y + 15, class: "val" }, fmt(r.value, 2)));
      if (!r.total) cum += r.value;
    });
    return s;
  }

  window.Charts = { diverging, bars, rangeBar, sparkline, forest, waterfall };
})();
