/* Parliament Tension Observatory - interactive charts (D3 v7).
   Data: window.SITE_DATA, built by topics/17_build_site.py. Colours come from CSS variables,
   so the light/dark switch needs no re-render. */
(() => {
  "use strict";
  const D = window.SITE_DATA;
  if (!D || !window.d3) {
    document.body.insertAdjacentHTML("afterbegin",
      '<p style="padding:16px;background:#fde8e4">Data or chart library failed to load.</p>');
    return;
  }

  /* ---------- shared helpers ---------- */
  const fmt = d3.format("+.2f");
  const fmt2 = d3.format(".2f");
  const pct = d3.format(".1%");
  const tip = document.getElementById("tip");

  function showTip(html, ev) {
    tip.innerHTML = html;
    tip.style.opacity = 1;
    const pad = 14, w = tip.offsetWidth, h = tip.offsetHeight;
    let x = ev.clientX + pad, y = ev.clientY + pad;
    if (x + w > window.innerWidth - 8) x = ev.clientX - w - pad;
    if (y + h > window.innerHeight - 8) y = ev.clientY - h - pad;
    tip.style.left = Math.max(8, x) + "px";
    tip.style.top = Math.max(8, y) + "px";
  }
  const hideTip = () => { tip.style.opacity = 0; };

  /* segmented control: one value pressed */
  function seg(id, onChange) {
    const el = document.getElementById(id);
    el.addEventListener("click", e => {
      const b = e.target.closest("button");
      if (!b) return;
      el.querySelectorAll("button").forEach(x => x.setAttribute("aria-pressed", x === b));
      onChange(b.dataset.v);
    });
    return () => el.querySelector('[aria-pressed="true"]').dataset.v;
  }

  /* symbol path for a shape name (secondary cue next to colour) */
  const SYM = { circle: d3.symbolCircle, triangle: d3.symbolTriangle, square: d3.symbolSquare,
                diamond: d3.symbolDiamond, line: null };
  function symPath(shape, size) { return d3.symbol(SYM[shape] || d3.symbolCircle, size)(); }
  function swatch(color, shape) {
    if (shape === "line")
      return `<svg width="18" height="10" aria-hidden="true"><line x1="1" x2="17" y1="5" y2="5" stroke="${color}" stroke-width="3" stroke-linecap="round"/></svg>`;
    return `<svg width="14" height="14" viewBox="-7 -7 14 14" aria-hidden="true"><path d="${symPath(shape, 80)}" fill="${color}"/></svg>`;
  }

  /* toggle chips; items: [{key,label,color,shape}] ; returns the Set of active keys */
  function chips(id, items, active, onChange) {
    const el = document.getElementById(id);
    el.innerHTML = "";
    items.forEach(it => {
      const b = document.createElement("button");
      b.type = "button"; b.className = "chip";
      b.setAttribute("aria-pressed", active.has(it.key));
      b.innerHTML = (it.color ? swatch(it.color, it.shape) : "") + it.label;
      b.addEventListener("click", () => {
        if (active.has(it.key)) { if (active.size > 1) active.delete(it.key); } else active.add(it.key);
        b.setAttribute("aria-pressed", active.has(it.key));
        el.querySelectorAll("button").forEach((x, i) => x.setAttribute("aria-pressed", active.has(items[i].key)));
        onChange();
      });
      el.appendChild(b);
    });
    return active;
  }

  function svgIn(id, width, height) {
    const host = document.getElementById(id);
    host.innerHTML = "";
    return d3.select(host).append("svg")
      .attr("viewBox", `0 0 ${width} ${height}`)
      .attr("width", width).attr("height", height)
      .attr("role", "img");
  }
  const widthOf = id => Math.max(300, document.getElementById(id).clientWidth);
  const approx = src => src === "digitised"
    ? '<span class="badge" title="Values read off the figure, to be replaced by the exact export">approx.</span> ' : "";

  /* ======================================================================
     0. THE MEASURE - correlation circles
     ====================================================================== */
  const P = D.pca;
  const FAMILY = [
    { key: "nrc_V", label: "Valence" }, { key: "nrc_A", label: "Arousal" },
    { key: "nrc_D", label: "Dominance" }, { key: "ctx", label: "Context" }];
  const famOf = f => f.startsWith("ctx") ? "ctx" : f.slice(0, 5);
  const pcaState = { view: "aligned", fam: new Set(FAMILY.map(f => f.key)) };

  function describe(f) {
    const base = { nrc_V: "valence (negative ↔ positive words)", nrc_A: "arousal (calm ↔ excited words)",
                   nrc_D: "dominance (submissive ↔ in-control words)" }[f.slice(0, 5)];
    const stat = f.replace(/^nrc_[VAD]_/, "")
      .replace(/^q(\d+)$/, "$1th percentile").replace("fraction_below_040", "share of words below 0.40")
      .replace("fraction_above_060", "share of words above 0.60").replace("std", "spread (std)");
    if (base) return `${stat} of ${base}`;
    return f.replace(/^ctx_/, "context: ").replace(/_/g, " ");
  }

  function drawPCA() {
    const v = P[pcaState.view];
    const W = Math.min(widthOf("pca-chart"), 560);
    const m = 44, R = (W - 2 * m) / 2, cx = W / 2, cy = m + R + 4, H = cy + R + 34;
    const svg = svgIn("pca-chart", W, H)
      .attr("aria-label", `Correlation circle, ${v.x_label} against ${v.y_label}`);
    const s = d3.scaleLinear().domain([-1, 1]).range([-R, R]);
    const g = svg.append("g").attr("transform", `translate(${cx},${cy})`);
    g.append("circle").attr("r", R).attr("fill", "none").style("stroke", "var(--ink-3)");
    g.append("circle").attr("r", R / 2).attr("fill", "none").style("stroke", "var(--grid)");
    g.append("line").attr("x1", -R).attr("x2", R).style("stroke", "var(--line)");
    g.append("line").attr("y1", -R).attr("y2", R).style("stroke", "var(--line)");
    g.append("text").attr("class", "annot").attr("x", 0).attr("y", R + 26).attr("text-anchor", "middle")
      .text(`${v.x_label} (${pct(v.x_var)} of variance) →`);
    g.append("text").attr("class", "annot").attr("x", 0).attr("y", -R - 10).attr("text-anchor", "middle")
      .text(`↑ ${v.y_label} (${pct(v.y_var)})`);
    if (pcaState.view === "aligned") {
      g.append("text").attr("class", "annot").attr("x", R - 4).attr("y", -6).attr("text-anchor", "end")
        .style("fill", "var(--c-up)").style("font-weight", 600).text("tenser");
      g.append("text").attr("class", "annot").attr("x", -R + 4).attr("y", -6)
        .style("fill", "var(--c-down)").style("font-weight", 600).text("calmer");
    }
    const defs = svg.append("defs");
    ["up", "down"].forEach(k => defs.append("marker").attr("id", "ah-" + k).attr("viewBox", "0 -5 10 10")
      .attr("refX", 8).attr("markerWidth", 6).attr("markerHeight", 6).attr("orient", "auto")
      .append("path").attr("d", "M0,-4L9,0L0,4").style("fill", `var(--c-${k})`));

    const feats = v.features.map(([f, x, y]) => ({ f, x, y, fam: famOf(f), up: x >= 0 }));
    const arrows = g.selectAll("g.arrow").data(feats).join("g").attr("class", "arrow")
      .classed("dim", d => !pcaState.fam.has(d.fam));
    arrows.append("line").attr("x1", 0).attr("y1", 0)
      .attr("x2", d => s(d.x) * 0.97).attr("y2", d => -s(d.y) * 0.97)
      .style("stroke", d => d.up ? "var(--c-up)" : "var(--c-down)").attr("stroke-width", 2)
      .attr("marker-end", d => `url(#ah-${d.up ? "up" : "down"})`);
    // labels: long arrows only, unless a single family is selected
    const showAll = pcaState.fam.size === 1;
    arrows.filter(d => showAll || Math.hypot(d.x, d.y) > 0.7 && pcaState.fam.has(d.fam))
      .append("text").attr("class", "annot")
      // labels sit inside the circle (toward the centre) so they never leave the card
      .attr("x", d => s(d.x) + (d.x >= 0 ? -4 : 4)).attr("y", d => -s(d.y) + (d.y >= 0 ? -6 : 14))
      .attr("text-anchor", d => d.x >= 0 ? "end" : "start").style("font-size", "11px")
      .text(d => d.f.replace("fraction", "frac"));
    arrows.append("line").attr("class", "hit").attr("x1", 0).attr("y1", 0)
      .attr("x2", d => s(d.x)).attr("y2", d => -s(d.y)).style("stroke", "transparent").attr("stroke-width", 14)
      .on("pointermove", (ev, d) => {
        arrows.classed("dim", a => a !== d);
        showTip(`<b>${d.f}</b><br>${describe(d.f)}<br><span class="muted">corr. with ${v.x_label}: ${fmt2(d.x)} · with ${v.y_label}: ${fmt2(d.y)}</span>`, ev);
      })
      .on("pointerleave", () => { arrows.classed("dim", a => !pcaState.fam.has(a.fam)); hideTip(); });

    document.getElementById("pca-note").innerHTML = approx(P.source) +
      (pcaState.view === "aligned"
        ? "Arrows = correlation of each feature with the Anger Score (horizontal) and with the best axis uncorrelated with it (vertical). Negativity and high arousal pull right; positive valence pulls left. Hover an arrow for details."
        : "A classical PCA mixes everything: its first axis is mostly about how extreme a speech's words are (max, spread), in either direction. That is why we anchor the score instead.");
  }
  seg("pca-view", v => { pcaState.view = v; drawPCA(); });
  chips("pca-family", FAMILY, pcaState.fam, drawPCA);

  // V1 recipe bars
  (() => {
    const w = P.v1_weights, max = d3.max(Object.values(w), Math.abs);
    document.getElementById("recipe").innerHTML = Object.entries(w).map(([k, val]) => {
      const len = Math.abs(val) / max * 50;
      const left = val >= 0 ? 50 : 50 - len;
      const col = val > 0 ? "var(--c-up)" : "var(--c-down)";
      return `<div class="bar-row"><code>${k}</code><div class="track" title="${fmt(val)}">` +
        (val ? `<div class="fill" style="left:${left}%;width:${len}%;background:${col}"></div>` : "") +
        `</div></div>`;
    }).join("") +
      `<div class="bar-row"><span></span><div style="display:flex;justify-content:space-between" class="annot"><span style="color:var(--c-down)">← calmer</span><span style="color:var(--c-up)">tenser →</span></div></div>`;
  })();

  /* ======================================================================
     1. TOPICS - dot plot
     ====================================================================== */
  const T = D.topics;
  const CHAMBERS = [
    { key: "assemblee", label: "Assemblée", color: "var(--c-assemblee)", shape: "circle" },
    { key: "senat", label: "Sénat", color: "var(--c-senat)", shape: "triangle" },
    { key: "uk_commons", label: "Commons", color: "var(--c-commons)", shape: "square" },
    { key: "us_congress", label: "Congress", color: "var(--c-congress)", shape: "diamond" }];
  const COUNTRIES = [
    { key: "France", label: "France", color: "var(--c-assemblee)", shape: "circle" },
    { key: "UK", label: "UK", color: "var(--c-commons)", shape: "square" },
    { key: "US", label: "US", color: "var(--c-congress)", shape: "diamond" }];
  const METRIC = {
    tension: { label: "Tension (Anger Score)", left: "← calmer", right: "tenser →" },
    valence: { label: "Valence", left: "← more negative", right: "more positive →" },
    arousal: { label: "Arousal", left: "← calmer words", right: "more excited words →" },
    intensity: { label: "Emotional intensity", left: "← more neutral", right: "more emotional →" }};
  const topState = { metric: "tension", level: "country",
    on: { country: new Set(COUNTRIES.map(c => c.key)), parliament: new Set(CHAMBERS.map(c => c.key)) },
    ci: false };

  // cells: topic x series with value, se, n
  function topicCells() {
    const m = topState.metric, out = [];
    const rec = T.records;
    if (topState.level === "parliament") {
      rec.forEach(r => out.push({ topic: r.topic, key: r.parliament_id, label: r.parliament,
        v: r[m], se: r[m + "_se"], n: r.n_speeches, share: r.share_of_speeches }));
    } else {
      d3.groups(rec, r => r.topic, r => r.country).forEach(([topic, byC]) => byC.forEach(([c, rs]) => {
        const v = d3.mean(rs, r => r[m]);
        const se = Math.sqrt(d3.sum(rs, r => r[m + "_se"] ** 2)) / rs.length;
        out.push({ topic, key: c, label: c === "France" ? "France (mean of Assemblée and Sénat)" : rs[0].parliament,
          v, se, n: d3.sum(rs, r => r.n_speeches) });
      }));
    }
    return out;
  }

  function drawTopics() {
    const series = topState.level === "country" ? COUNTRIES : CHAMBERS;
    const on = topState.on[topState.level];
    const byKey = Object.fromEntries(series.map(s => [s.key, s]));
    const cells = topicCells().filter(c => on.has(c.key));
    const topics = d3.groups(cells, c => c.topic)
      .map(([t, cs]) => ({ t, cs, mean: d3.mean(cs, c => c.v) }))
      .sort((a, b) => b.mean - a.mean);
    const W = widthOf("topics-chart"), narrow = W < 560;
    const ml = narrow ? 132 : 210, mr = 20, mt = 26, rowH = 38;
    const H = mt + topics.length * rowH + 34;
    const svg = svgIn("topics-chart", W, H).attr("aria-label", `${METRIC[topState.metric].label} by topic`);
    const ext = d3.extent(cells.flatMap(c => topState.ci ? [c.v - 1.96 * c.se, c.v + 1.96 * c.se] : [c.v]));
    const x = d3.scaleLinear().domain([Math.min(-0.15, ext[0]), Math.max(0.15, ext[1])]).nice().range([ml, W - mr]);
    const y = (i) => mt + i * rowH + rowH / 2;

    svg.append("g").attr("class", "grid").selectAll("line").data(x.ticks(6)).join("line")
      .attr("x1", d => x(d)).attr("x2", d => x(d)).attr("y1", mt - 6).attr("y2", H - 30);
    svg.append("line").attr("class", "zero").attr("x1", x(0)).attr("x2", x(0)).attr("y1", mt - 14).attr("y2", H - 30);
    svg.append("text").attr("class", "annot").attr("x", x(0) + 4).attr("y", mt - 12).text("average speech of the same chamber");
    svg.append("g").attr("class", "axis").attr("transform", `translate(0,${H - 30})`)
      .call(d3.axisBottom(x).ticks(6).tickFormat(d3.format("+.1f")).tickSize(0).tickPadding(6))
      .call(g => g.select(".domain").remove());
    svg.append("text").attr("class", "annot").attr("x", ml).attr("y", H - 2).text(METRIC[topState.metric].left);
    svg.append("text").attr("class", "annot").attr("x", W - mr).attr("y", H - 2).attr("text-anchor", "end")
      .text(METRIC[topState.metric].right + " (standard deviations)");

    const rows = svg.selectAll("g.row").data(topics).join("g").attr("class", "row");
    rows.append("rect").attr("class", "hit").attr("x", 0).attr("width", W).attr("y", (d, i) => y(i) - rowH / 2).attr("height", rowH);
    rows.append("text").attr("class", (d, i) => "row-label" + (topState.metric === "tension" && i < 2 ? " strong" : ""))
      .attr("x", ml - 14).attr("y", (d, i) => y(i) + 5).attr("text-anchor", "end")
      .text(d => narrow ? d.t.replace("Foreign affairs", "Foreign aff.").replace("& democracy", "& democ.") : d.t);
    rows.append("line").attr("x1", d => x(d3.min(d.cs, c => c.v))).attr("x2", d => x(d3.max(d.cs, c => c.v)))
      .attr("y1", (d, i) => y(i)).attr("y2", (d, i) => y(i))
      .style("stroke", (d, i) => topState.metric === "tension" && i < 2 ? "color-mix(in srgb, var(--accent) 40%, transparent)" : "var(--line)")
      .attr("stroke-width", 6).attr("stroke-linecap", "round");
    rows.each(function (d, i) {
      const g = d3.select(this);
      if (topState.ci) g.selectAll("line.ci").data(d.cs).join("line").attr("class", "ci")
        .attr("x1", c => x(c.v - 1.96 * c.se)).attr("x2", c => x(c.v + 1.96 * c.se))
        .attr("y1", y(i)).attr("y2", y(i)).style("stroke", c => byKey[c.key].color).attr("stroke-width", 2).attr("opacity", .55);
      g.selectAll("path.dot").data(d.cs).join("path").attr("class", "dot")
        .attr("d", c => symPath(byKey[c.key].shape, narrow ? 110 : 150))
        .attr("transform", c => `translate(${x(c.v)},${y(i)})`)
        .style("fill", c => byKey[c.key].color).style("stroke", "var(--surface)").attr("stroke-width", 2)
        .on("pointermove", (ev, c) => showTip(
          `<b>${c.topic}</b><br>${c.label}<br>${METRIC[topState.metric].label}: <b>${fmt(c.v)}</b> SD` +
          `<br><span class="muted">95% CI ${fmt(c.v - 1.96 * c.se)} to ${fmt(c.v + 1.96 * c.se)} · ${d3.format(",")(c.n)} speeches</span>`, ev))
        .on("pointerleave", hideTip);
    });
    rows.on("pointerenter", function () { const me = this; rows.classed("dim", function () { return this !== me; }); })
      .on("pointerleave", () => rows.classed("dim", false));

    const notes = {
      tension: "Tension = Anger Score (6-feature version V1), z-scored within each chamber.",
      valence: "Valence alone mostly reflects each topic's vocabulary: public finances and immigration are negative everywhere.",
      arousal: "Arousal = share of high-arousal words, z-scored within each chamber.",
      intensity: "Intensity = distance of valence from neutral, in either direction." };
    document.getElementById("topics-note").textContent =
      notes[topState.metric] + " 0 = average speech of the same chamber; unit = 1 standard deviation. UK data to 2019, other chambers to 2024. Hover a dot for the numbers.";
  }
  function topicChips() {
    const series = topState.level === "country" ? COUNTRIES : CHAMBERS;
    chips("top-series", series, topState.on[topState.level], drawTopics);
  }
  seg("top-metric", v => { topState.metric = v; drawTopics(); });
  seg("top-level", v => { topState.level = v; topicChips(); drawTopics(); });
  document.getElementById("top-ci").addEventListener("change", e => { topState.ci = e.target.checked; drawTopics(); });
  topicChips();

  /* ======================================================================
     2. EVENTS - forest plot
     ====================================================================== */
  const E = D.events;
  const evState = { win: "first", event: "all", level: "all" };
  const evNames = [...new Set(E.rows.map(r => r.event))];
  const evSel = document.getElementById("ev-event");
  evSel.innerHTML = `<option value="all">All events</option>` +
    evNames.map(n => `<option>${n}</option>`).join("");
  evSel.addEventListener("change", () => { evState.event = evSel.value; drawEvents(); });
  const verdict = c => c.lo > 0 ? "up" : c.hi < 0 ? "down" : "flat";
  const VERD = { up: "Increase (interval excludes zero)", down: "Decrease (interval excludes zero)", flat: "Inconclusive (interval includes zero)" };
  document.getElementById("events-legend").innerHTML = Object.entries(VERD)
    .map(([k, l]) => `<span>${swatch(`var(--c-${k})`, "circle")}${l}</span>`).join("");

  function drawEvents() {
    const rows = E.rows.filter(r => (evState.event === "all" || r.event === evState.event) &&
      (evState.level === "all" || r.level === evState.level) && r[evState.win].delta != null);
    const groups = d3.groups(rows, r => r.event);
    const W = widthOf("events-chart"), narrow = W < 560;
    const ml = narrow ? 120 : 190, mr = 20, rowH = 30, headH = 34, mt = 8;
    const H = mt + groups.length * headH + rows.length * rowH + 34;
    const svg = svgIn("events-chart", W, H).attr("aria-label", "Change in Anger Score after events");
    const all = E.rows.flatMap(r => [r.first.lo, r.first.hi, r.post.lo, r.post.hi]).filter(v => v != null);
    const x = d3.scaleLinear().domain(d3.extent(all)).nice().range([ml, W - mr]);
    svg.append("g").attr("class", "grid").selectAll("line").data(x.ticks(7)).join("line")
      .attr("x1", d => x(d)).attr("x2", d => x(d)).attr("y1", mt).attr("y2", H - 30);
    svg.append("line").attr("class", "zero").attr("x1", x(0)).attr("x2", x(0)).attr("y1", mt).attr("y2", H - 30);
    svg.append("g").attr("class", "axis").attr("transform", `translate(0,${H - 30})`)
      .call(d3.axisBottom(x).ticks(7).tickFormat(d3.format("+.1f")).tickSize(0).tickPadding(6))
      .call(g => g.select(".domain").remove());
    svg.append("text").attr("class", "annot").attr("x", W - mr).attr("y", H - 2).attr("text-anchor", "end")
      .text("change in Anger Score vs. before the event (SD) →");

    let yy = mt;
    if (!rows.length) svg.append("text").attr("class", "annot").attr("x", ml).attr("y", 30).text("No series for this selection.");
    groups.forEach(([ev, rs]) => {
      const r0 = rs[0];
      svg.append("text").attr("class", "group-label").attr("x", 0).attr("y", yy + 22)
        .text(`${ev} (${r0.date.slice(0, 4)})`);
      if (!narrow) svg.append("text").attr("class", "annot").attr("x", W - mr).attr("y", yy + 22).attr("text-anchor", "end").text(r0.theme);
      yy += headH;
      rs.forEach(r => {
        const c = r[evState.win], k = verdict(c), cy = yy + rowH / 2;
        const g = svg.append("g");
        g.append("rect").attr("class", "hit").attr("x", 0).attr("width", W).attr("y", yy).attr("height", rowH);
        g.append("text").attr("class", "row-label").attr("x", ml - 14).attr("y", cy + 5).attr("text-anchor", "end").text(r.series);
        g.append("line").attr("x1", x(c.lo)).attr("x2", x(c.hi)).attr("y1", cy).attr("y2", cy)
          .style("stroke", `var(--c-${k})`).attr("stroke-width", 2.5).attr("stroke-linecap", "round");
        g.append("circle").attr("cx", x(c.delta)).attr("cy", cy).attr("r", 6)
          .style("fill", `var(--c-${k})`).style("stroke", "var(--surface)").attr("stroke-width", 2);
        g.on("pointermove", e => showTip(`<b>${r.event}</b> · ${r.series}<br>${evState.win === "first" ? "First 30 days" : "Average up to 180 days"}: <b>${fmt(c.delta)}</b><br><span class="muted">95% CI ${fmt(c.lo)} to ${fmt(c.hi)} · ${VERD[k].split(" (")[0]}</span>`, e))
          .on("pointerleave", hideTip);
        yy += rowH;
      });
    });
    document.getElementById("events-note").innerHTML = approx(E.source) + E.description +
      " Associations, not causal effects. Event date = day 0; reference = the period just before.";
  }
  seg("ev-window", v => { evState.win = v; drawEvents(); });
  seg("ev-level", v => { evState.level = v; drawEvents(); });

  /* ======================================================================
     3. MEMORY - attention after a press peak
     ====================================================================== */
  const M = D.memory;
  const ACTORS = [
    { key: "Press", label: "Press", color: "var(--c-press)", shape: "line" },
    { key: "Citizens", label: "Citizens (Google searches)", color: "var(--c-citizens)", shape: "line" },
    { key: "Parliament", label: "Parliament", color: "var(--c-parliament)", shape: "line" }];
  const memState = { on: new Set(ACTORS.map(a => a.key)), band: true };

  function drawMemory() {
    const W = widthOf("memory-chart"), narrow = W < 560;
    const ml = 44, mr = narrow ? 16 : 150, mt = 16, mb = 40, H = narrow ? 300 : 380;
    const svg = svgIn("memory-chart", W, H).attr("aria-label", "Attention after a press peak, by audience");
    const curves = d3.group(M.curves, c => c.actor);
    const x = d3.scaleLinear().domain([-6, 12]).range([ml, W - mr]);
    const lo = d3.min(M.curves, c => c.mean - (memState.band ? c.sem : 0));
    const y = d3.scaleLinear().domain([Math.min(-0.3, lo), 1.1]).nice().range([H - mb, mt]);
    svg.append("g").attr("class", "grid").selectAll("line").data(y.ticks(6)).join("line")
      .attr("x1", ml).attr("x2", W - mr).attr("y1", d => y(d)).attr("y2", d => y(d));
    svg.append("g").attr("class", "axis").attr("transform", `translate(${ml},0)`)
      .call(d3.axisLeft(y).ticks(6).tickSize(0).tickPadding(6)).call(g => g.select(".domain").remove());
    svg.append("g").attr("class", "axis").attr("transform", `translate(0,${H - mb})`)
      .call(d3.axisBottom(x).ticks(9).tickSize(0).tickPadding(8)).call(g => g.select(".domain").remove());
    svg.append("text").attr("class", "annot").attr("x", W - mr).attr("y", H - 4).attr("text-anchor", "end")
      .text("months from the press peak →");
    svg.append("line").attr("class", "zero").attr("x1", x(0)).attr("x2", x(0)).attr("y1", mt).attr("y2", H - mb);
    svg.append("text").attr("class", "annot").attr("x", x(0) + 4).attr("y", mt + 10).text("press peak");
    svg.append("line").attr("x1", ml).attr("x2", W - mr).attr("y1", y(0.5)).attr("y2", y(0.5))
      .style("stroke", "var(--ink-3)").attr("stroke-dasharray", "1 4");
    svg.append("text").attr("class", "annot").attr("x", ml + 4).attr("y", y(0.5) - 5).text("half of the peak");

    const line = d3.line().x(d => x(d.rel)).y(d => y(d.mean)).curve(d3.curveMonotoneX);
    const area = d3.area().x(d => x(d.rel)).y0(d => y(d.mean - d.sem)).y1(d => y(d.mean + d.sem)).curve(d3.curveMonotoneX);
    const shown = ACTORS.filter(a => memState.on.has(a.key));
    const ends = [];
    shown.forEach(a => {
      const c = (curves.get(a.key) || []).slice().sort((p, q) => p.rel - q.rel);
      if (memState.band) svg.append("path").datum(c).attr("d", area).style("fill", a.color).attr("opacity", .12);
      svg.append("path").datum(c).attr("d", line).attr("fill", "none").style("stroke", a.color).attr("stroke-width", 2.5);
      const hl = M.half_life_mean[a.key];
      const last = c[c.length - 1];
      ends.push({ a, y: y(last.mean), hl });
    });
    if (!narrow) {  // direct labels at the right end, de-overlapped
      ends.sort((p, q) => p.y - q.y);
      for (let i = 1; i < ends.length; i++) ends[i].y = Math.max(ends[i].y, ends[i - 1].y + 34);
      ends.forEach(e => {
        const t = svg.append("text").attr("x", W - mr + 8).attr("y", e.y).style("fill", "var(--ink)").style("font-size", "13px");
        t.append("tspan").style("font-weight", 700).text(e.a.key);
        t.append("tspan").attr("x", W - mr + 8).attr("dy", 15).style("fill", "var(--ink-3)").text(`half-life ${d3.format(".1f")(e.hl)} months`);
      });
    } else {
      document.getElementById("memory-chart").insertAdjacentHTML("beforeend",
        `<div class="legend">${shown.map(a => `<span>${swatch(a.color, "line")}${a.key} · ${d3.format(".1f")(M.half_life_mean[a.key])} mo</span>`).join("")}</div>`);
    }
    // crosshair
    const ch = svg.append("line").attr("y1", mt).attr("y2", H - mb).style("stroke", "var(--ink-3)").attr("opacity", 0);
    svg.append("rect").attr("class", "hit").attr("x", ml).attr("y", mt).attr("width", W - mr - ml).attr("height", H - mt - mb)
      .on("pointermove", ev => {
        const m = Math.round(x.invert(d3.pointer(ev)[0]));
        ch.attr("x1", x(m)).attr("x2", x(m)).attr("opacity", .6);
        const rowsHtml = shown.map(a => {
          const p = (curves.get(a.key) || []).find(c => c.rel === m);
          return p ? `${swatch(a.color, "line")} ${a.key}: <b>${fmt2(p.mean)}</b> <span class="muted">(${p.count} peaks)</span>` : "";
        }).join("<br>");
        showTip(`<b>${m > 0 ? "+" : ""}${m} month${Math.abs(m) === 1 ? "" : "s"}</b><br>${rowsHtml}`, ev);
      })
      .on("pointerleave", () => { ch.attr("opacity", 0); hideTip(); });
  }
  chips("mem-actors", ACTORS, memState.on, drawMemory);
  document.getElementById("mem-band").addEventListener("change", e => { memState.band = e.target.checked; drawMemory(); });

  // event table
  const PARL_NAME = { assemblee: "Assemblée", senat: "Sénat", us_congress: "Congress" };
  const peaks = d3.groups(M.events, e => `${e.country}|${e.topic}|${e.event}`).map(([k, es]) => {
    const [country, topic, event] = k.split("|");
    return { country, topic, event, es };
  }).sort((a, b) => d3.ascending(a.country, b.country) || d3.ascending(a.event, b.event));
  const mc = document.getElementById("mem-country"), mtp = document.getElementById("mem-topic");
  mc.innerHTML = `<option value="all">All</option><option value="FR">France</option><option value="US">US</option>`;
  mtp.innerHTML = `<option value="all">All</option>` + [...new Set(peaks.map(p => p.topic))].sort().map(t => `<option>${t}</option>`).join("");
  const cell = e => !e ? `<td class="na">–</td>` : e.reacted
    ? `<td>${e.half_life} mo</td>` : `<td class="na">no reaction</td>`;
  function drawMemTable() {
    const rows = peaks.filter(p => (mc.value === "all" || p.country === mc.value) && (mtp.value === "all" || p.topic === mtp.value));
    const monthName = ym => new Date(ym + "-01T00:00:00").toLocaleDateString("en-GB", { month: "short", year: "numeric" });
    document.getElementById("mem-table").innerHTML =
      `<thead><tr><th>Press peak</th><th>Country</th><th>Topic</th><th>Press</th><th>Citizens</th><th>Parliament</th></tr></thead><tbody>` +
      rows.map(p => {
        const by = a => p.es.find(e => e.actor === a);
        const parl = p.es.filter(e => e.actor === "Parliament");
        const parlTxt = parl.length ? parl.map(e => `${PARL_NAME[e.series.split("|")[1]] || ""}: ${e.reacted ? e.half_life + " mo" : "no reaction"}`).join("<br>") : "–";
        return `<tr><td>${monthName(p.event)}</td><td>${p.country === "FR" ? "France" : "US"}</td><td>${p.topic}</td>${cell(by("Press"))}${cell(by("Citizens"))}<td>${parlTxt}</td></tr>`;
      }).join("") + `</tbody>`;
  }
  mc.addEventListener("change", drawMemTable);
  mtp.addEventListener("change", drawMemTable);
  drawMemTable();

  /* ======================================================================
     4. AI - agriculture in the French Senate
     ====================================================================== */
  const A = D.agriculture;
  const AG = [
    { key: "agriculture", label: "Agriculture", color: "var(--c-agri)", shape: "circle" },
    { key: "other", label: "Other speeches", color: "var(--c-other)", shape: "square" },
    { key: "all", label: "All speeches", color: "var(--c-all)", shape: "diamond" }];
  const years = A.years.map(y => y.year);
  const agState = { on: new Set(["agriculture", "all"]), ci: true, marks: true, from: years[0], to: years[years.length - 1], vol: "n" };
  const fromSel = document.getElementById("ag-from"), toSel = document.getElementById("ag-to");
  fromSel.innerHTML = years.map(y => `<option${y === agState.from ? " selected" : ""}>${y}</option>`).join("");
  toSel.innerHTML = years.map(y => `<option${y === agState.to ? " selected" : ""}>${y}</option>`).join("");
  function onRange() {
    let f = +fromSel.value, t = +toSel.value;
    if (t - f < 2) { if (this === fromSel) t = Math.min(years[years.length - 1], f + 2); else f = Math.max(years[0], t - 2); }
    fromSel.value = agState.from = f; toSel.value = agState.to = t;
    drawAg();
  }
  fromSel.addEventListener("change", onRange);
  toSel.addEventListener("change", onRange);

  function agFrame(id, H) {
    const W = widthOf(id), ml = 48, mr = 16;
    const x = d3.scaleLinear().domain([agState.from - 0.5, agState.to + 0.5]).range([ml, W - mr]);
    return { W, H, ml, mr, x };
  }
  function drawMarkers(svg, x, top, bottom, labels) {
    if (!agState.marks) return;
    const ms = A.markers.filter(m => m.date >= agState.from - 0.5 && m.date <= agState.to + 0.5);
    ms.forEach((m, i) => {
      svg.append("line").attr("x1", x(m.date)).attr("x2", x(m.date)).attr("y1", top).attr("y2", bottom)
        .style("stroke", m.label.includes("ChatGPT") ? "var(--accent)" : "var(--ink-3)").attr("stroke-dasharray", "4 3");
      const [xr0, xr1] = x.range(), px = x(m.date);
      if (labels) svg.append("text").attr("class", "annot").attr("x", px).attr("y", top - 4 - (i % 2) * 13)
        .attr("text-anchor", px > xr1 - 60 ? "end" : px < xr0 + 60 ? "start" : "middle")
        .style("fill", m.label.includes("ChatGPT") ? "var(--accent)" : "var(--ink-3)")
        .style("font-weight", m.label.includes("ChatGPT") ? 700 : 400).text(m.label);
    });
  }
  function drawAg() {
    const data = A.years.filter(y => y.year >= agState.from && y.year <= agState.to);
    const narrow = widthOf("ag-chart") < 560;
    const f = agFrame("ag-chart", narrow ? 300 : 360), { W, H, ml, mr, x } = f, mt = 40, mb = 30;
    const svg = svgIn("ag-chart", W, H).attr("aria-label", "Mean Anger Score per year, French Senate");
    const shown = AG.filter(s => agState.on.has(s.key));
    const vals = data.flatMap(y => shown.flatMap(s => y[s.key] ? (agState.ci ? [y[s.key].lo, y[s.key].hi] : [y[s.key].mean]) : []));
    const y = d3.scaleLinear().domain(d3.extent(vals.concat([0]))).nice().range([H - mb, mt]);
    svg.append("g").attr("class", "grid").selectAll("line").data(y.ticks(5)).join("line")
      .attr("x1", ml).attr("x2", W - mr).attr("y1", d => y(d)).attr("y2", d => y(d));
    svg.append("g").attr("class", "axis").attr("transform", `translate(${ml},0)`)
      .call(d3.axisLeft(y).ticks(5).tickFormat(d3.format("+.1f")).tickSize(0).tickPadding(6)).call(g => g.select(".domain").remove());
    const step = narrow ? 2 : 1;
    svg.append("g").attr("class", "axis").attr("transform", `translate(0,${H - mb})`)
      .call(d3.axisBottom(x).tickValues(data.map(d => d.year).filter((v, i) => i % step === 0)).tickFormat(d3.format("d")).tickSize(0).tickPadding(8))
      .call(g => g.select(".domain").remove());
    drawMarkers(svg, x, mt, H - mb, true);
    shown.forEach(s => {
      const pts = data.map(d => ({ year: d.year, ...(d[s.key] || {}) , ok: !!d[s.key] }));
      if (agState.ci) svg.append("path").datum(pts)
        .attr("d", d3.area().defined(p => p.ok && p.lo != null).x(p => x(p.year)).y0(p => y(p.lo)).y1(p => y(p.hi)))
        .style("fill", s.color).attr("opacity", s.key === "agriculture" ? .14 : .1);
      svg.append("path").datum(pts).attr("d", d3.line().defined(p => p.ok).x(p => x(p.year)).y(p => y(p.mean)))
        .attr("fill", "none").style("stroke", s.color).attr("stroke-width", s.key === "agriculture" ? 2.5 : 2);
      svg.selectAll(null).data(pts.filter(p => p.ok)).join("path")
        .attr("d", symPath(s.shape, s.key === "agriculture" ? 70 : 45))
        .attr("transform", p => `translate(${x(p.year)},${y(p.mean)})`)
        .style("fill", s.color).style("stroke", "var(--surface)").attr("stroke-width", 1.5);
    });
    const ch = svg.append("line").attr("y1", mt).attr("y2", H - mb).style("stroke", "var(--ink-3)").attr("opacity", 0);
    svg.append("rect").attr("class", "hit").attr("x", ml).attr("y", mt).attr("width", W - ml - mr).attr("height", H - mt - mb)
      .on("pointermove", ev => {
        const yr = Math.round(x.invert(d3.pointer(ev)[0])), d = data.find(r => r.year === yr);
        if (!d) return;
        ch.attr("x1", x(yr)).attr("x2", x(yr)).attr("opacity", .6);
        showTip(`<b>${yr}${yr === 2026 ? " (partial)" : ""}</b><br>` + shown.map(s => d[s.key]
          ? `${swatch(s.color, s.shape)} ${s.label}: <b>${fmt(d[s.key].mean)}</b> <span class="muted">[${fmt(d[s.key].lo)}; ${fmt(d[s.key].hi)}]</span>`
          : `${swatch(s.color, s.shape)} ${s.label}: <span class="muted">too few speeches</span>`).join("<br>") +
          `<br><span class="muted">${d.n_agri} agricultural speeches · ${pct(d.agri_share)} of all</span>`, ev);
      })
      .on("pointerleave", () => { ch.attr("opacity", 0); hideTip(); });
    drawVol();
    document.getElementById("ag-note").innerHTML = approx(A.source) + A.description +
      " Dashed lines: farm protests and the public release of ChatGPT (30 Nov 2022).";
  }
  function drawVol() {
    const data = A.years.filter(y => y.year >= agState.from && y.year <= agState.to);
    const narrow = widthOf("ag-vol-chart") < 560;
    const f = agFrame("ag-vol-chart", narrow ? 180 : 210), { W, H, ml, mr, x } = f, mt = 12, mb = 30;
    const svg = svgIn("ag-vol-chart", W, H).attr("aria-label", "Agricultural speeches per year");
    const val = d => agState.vol === "n" ? d.n_agri : d.agri_share;
    const y = d3.scaleLinear().domain([0, d3.max(data, val)]).nice().range([H - mb, mt]);
    svg.append("g").attr("class", "grid").selectAll("line").data(y.ticks(4)).join("line")
      .attr("x1", ml).attr("x2", W - mr).attr("y1", d => y(d)).attr("y2", d => y(d));
    svg.append("g").attr("class", "axis").attr("transform", `translate(${ml},0)`)
      .call(d3.axisLeft(y).ticks(4).tickFormat(agState.vol === "n" ? d3.format("d") : d3.format(".0%")).tickSize(0).tickPadding(6))
      .call(g => g.select(".domain").remove());
    const step = narrow ? 2 : 1;
    svg.append("g").attr("class", "axis").attr("transform", `translate(0,${H - mb})`)
      .call(d3.axisBottom(x).tickValues(data.map(d => d.year).filter((v, i) => i % step === 0)).tickFormat(d3.format("d")).tickSize(0).tickPadding(8))
      .call(g => g.select(".domain").remove());
    const bw = Math.max(4, (x(1) - x(0)) - 4);
    svg.selectAll("path.bar").data(data).join("path").attr("class", "bar")
      .attr("d", d => {  // bar rounded at the data end only
        const x0 = x(d.year) - bw / 2, y0 = y(val(d)), h = (H - mb) - y0, r = Math.min(4, h, bw / 2);
        return `M${x0},${H - mb}V${y0 + r}Q${x0},${y0} ${x0 + r},${y0}H${x0 + bw - r}Q${x0 + bw},${y0} ${x0 + bw},${y0 + r}V${H - mb}Z`;
      })
      .style("fill", d => d.year === 2025 ? "var(--c-agri)" : "color-mix(in srgb, var(--c-agri) 55%, var(--surface))")
      .on("pointermove", (ev, d) => showTip(`<b>${d.year}${d.year === 2026 ? " (partial)" : ""}</b><br>${d.n_agri} agricultural speeches<br>${pct(d.agri_share)} of all Senate speeches`, ev))
      .on("pointerleave", hideTip);
    drawMarkers(svg, x, mt, H - mb, false);
  }
  chips("ag-series", AG, agState.on, drawAg);
  document.getElementById("ag-ci").addEventListener("change", e => { agState.ci = e.target.checked; drawAg(); });
  document.getElementById("ag-marks").addEventListener("change", e => { agState.marks = e.target.checked; drawAg(); });
  seg("ag-volume", v => { agState.vol = v; drawVol(); });

  /* ---------- data status, theme, nav, resize ---------- */
  const st = ["pca", "events", "agriculture"].filter(k => D[k].source === "digitised");
  document.getElementById("data-status").innerHTML = st.length
    ? `${approx("digitised")}Charts marked "approx." use values read off the team's figures; they will be replaced by the exact export.`
    : "All charts use exact exports of the analysis.";

  document.getElementById("theme-btn").addEventListener("click", () => {
    const root = document.documentElement;
    const dark = root.dataset.theme ? root.dataset.theme === "dark" : matchMedia("(prefers-color-scheme: dark)").matches;
    root.dataset.theme = dark ? "light" : "dark";
    try { localStorage.setItem("theme", root.dataset.theme); } catch (e) {}
  });

  const links = [...document.querySelectorAll(".topbar nav a")];
  const io = new IntersectionObserver(es => es.forEach(e => {
    if (e.isIntersecting) links.forEach(a => a.classList.toggle("on", a.getAttribute("href") === "#" + e.target.id));
  }), { rootMargin: "-40% 0px -55% 0px" });
  document.querySelectorAll("section.chapter").forEach(s => io.observe(s));

  function drawAll() { drawPCA(); drawTopics(); drawEvents(); drawMemory(); drawAg(); }
  let rt;
  let lastW = window.innerWidth;
  window.addEventListener("resize", () => {
    if (window.innerWidth === lastW) return;
    lastW = window.innerWidth;
    clearTimeout(rt); rt = setTimeout(drawAll, 150);
  });
  drawAll();
})();
