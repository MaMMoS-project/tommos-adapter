// Magnetization of each field step next to the hysteresis curve.
{
  const ui = layout("drag to rotate · scroll to zoom · right-drag to pan");
  const scene = await magnetScene(ui, DATA);
  const steps = DATA.B.length;

  // Side panel: hysteresis curve and per-region table; clicking a row hides or shows that region.
  const chart = el("svg", { width: "100%", height: 230, style: "overflow:visible;cursor:crosshair" });
  const regions = regionToggles(DATA.names.map((s) => s.replaceAll("_", " ")), DATA.colors, scene.setShown);
  const cells = regions.rows.map((row) => {
    const tds = [0, 1, 2, 3].map(() => el("td"));
    row.append(...tds);
    return tds;
  });
  const header = el("tr");
  header.innerHTML = ["region", "x", "y", "z"].map((c, k) => `<th>${k ? `⟨m<sub>${c}</sub>⟩` : c}</th>`).join("")
    + "<th>|⟨m⟩|</th>";
  ui.side.append(
    el("div", {}, el("div", { class: "title" }, "Hysteresis curve"),
      el("div", { class: "sub" }, "Polarization along the field; click or drag in the plot to pick a step.")),
    chart,
    el("div", { class: "title" }, "Mean magnetization per region"),
    el("table", {}, header, ...regions.rows),
    regions.buttons,
    el("div", { class: "sub" }, `Applied field along (${DATA.axis.map((x) => +x.toFixed(3)).join(", ")}).`),
  );

  let step = 0;

  /** Show field step ``i`` in the scene, the curve and the table. */
  function show(i) {
    step = i;
    scene.show(i);
    cells.forEach((tds, g) => {
      const m = scene.mean(i, g);
      [m.x, m.y, m.z, m.length()].forEach((x, k) => { tds[k].textContent = x.toFixed(3); });
    });
    const b = DATA.B[i];
    readout.innerHTML = `step ${i} of ${steps - 1} · <b>B = ${signed(b)} ${DATA.B_unit}</b>`
      + ` · J = ${signed(DATA.J[i])} ${DATA.J_unit}`;
    drawChart();
  }

  // Hysteresis curve in SVG, redrawn on every step.
  const ticks = (lo, hi, count) => {
    const raw = (hi - lo) / count;
    const mag = 10 ** Math.floor(Math.log10(raw));
    const unit = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((m) => m >= raw);
    const out = [];
    for (let t = Math.ceil(lo / unit) * unit; t <= hi + 1e-9 * unit; t += unit) out.push(Math.round(t / unit) * unit);
    return out;
  };
  // A zero span would give a zero tick unit and an endless tick loop.
  const pad = (lo, hi) => { const span = hi - lo || 1; return [lo - 0.05 * span, hi + 0.05 * span]; };
  const [x0, x1] = pad(Math.min(...DATA.B), Math.max(...DATA.B));
  const [y0, y1] = pad(Math.min(...DATA.J, 0), Math.max(...DATA.J, 0));
  let hover = null;
  const margin = { l: 44, r: 10, t: 22, b: 40 };
  const H = 230;
  const width = () => chart.getBoundingClientRect().width || 320;
  const sx = (x) => margin.l + ((x - x0) / (x1 - x0)) * (width() - margin.l - margin.r);
  const sy = (y) => H - margin.b - ((y - y0) / (y1 - y0)) * (H - margin.t - margin.b);

  /** Draw the axes, the curve, its part up to the current step, and markers for that step and the hovered one. */
  function drawChart() {
    const W = width();
    const path = (a, b) => DATA.B.slice(a, b)
      .map((x, k) => `${k ? "L" : "M"}${sx(x).toFixed(1)},${sy(DATA.J[a + k]).toFixed(1)}`).join("");
    const grid = css("--grid");
    const parts = [];
    for (const t of ticks(x0, x1, 5)) {
      const stroke = t === 0 ? css("--border") : grid;
      parts.push(el("line", { x1: sx(t), x2: sx(t), y1: margin.t, y2: H - margin.b, stroke }));
      parts.push(el("text", { x: sx(t), y: H - margin.b + 16, "text-anchor": "middle" }, `${+t.toFixed(6)}`));
    }
    for (const t of ticks(y0, y1, 4)) {
      const stroke = t === 0 ? css("--border") : grid;
      parts.push(el("line", { x1: margin.l, x2: W - margin.r, y1: sy(t), y2: sy(t), stroke }));
      parts.push(el("text", { x: margin.l - 6, y: sy(t) + 4, "text-anchor": "end" }, `${+t.toFixed(6)}`));
    }
    parts.push(el("text", { x: (W + margin.l - margin.r) / 2, y: H - 4, "text-anchor": "middle" },
      `applied field B (${DATA.B_unit})`));
    parts.push(el("text", { x: margin.l - 6, y: 10, "text-anchor": "start" }, `J (${DATA.J_unit})`));
    const line = { fill: "none", "stroke-linejoin": "round", "stroke-linecap": "round" };
    parts.push(el("path", { ...line, d: path(0, steps), stroke: css("--text-3"), "stroke-width": 1.5, opacity: 0.6 }));
    parts.push(el("path", { ...line, d: path(0, step + 1), stroke: css("--ink"), "stroke-width": 2 }));
    if (hover !== null && hover !== step) {
      parts.push(el("circle", { cx: sx(DATA.B[hover]), cy: sy(DATA.J[hover]), r: 4, fill: css("--surface"),
        stroke: css("--text-2"), "stroke-width": 1.5 }));
    }
    parts.push(el("circle", { cx: sx(DATA.B[step]), cy: sy(DATA.J[step]), r: 5.5, fill: css("--ink"),
      stroke: css("--surface"), "stroke-width": 2 }));
    chart.replaceChildren(...parts);
  }

  const tip = el("div", { class: "tip" });
  ui.side.style.position = "relative";
  ui.side.append(tip);
  // Nearest in screen space, so that both branches of a closed loop can be picked.
  const nearest = (event) => {
    const r = chart.getBoundingClientRect();
    const [px, py] = [event.clientX - r.left, event.clientY - r.top];
    let best = 0;
    let bestDistance = Infinity;
    DATA.B.forEach((b, k) => {
      const d = (sx(b) - px) ** 2 + (sy(DATA.J[k]) - py) ** 2;
      if (d < bestDistance) { best = k; bestDistance = d; }
    });
    return best;
  };
  chart.addEventListener("pointermove", (event) => {
    hover = nearest(event);
    if (event.buttons) player.set(hover);
    const r = ui.side.getBoundingClientRect();
    tip.innerHTML = `step ${hover}<br>B = ${signed(DATA.B[hover])} ${DATA.B_unit}`
      + `<br>J = ${signed(DATA.J[hover])} ${DATA.J_unit}`;
    const top = event.clientY - r.top + ui.side.scrollTop + 12;
    Object.assign(tip.style, { display: "block", left: `${event.clientX - r.left + 12}px`, top: `${top}px` });
    drawChart();
  });
  chart.addEventListener("pointerdown", (event) => {
    chart.setPointerCapture(event.pointerId);
    player.stop();
    player.set(nearest(event));
  });
  chart.addEventListener("pointerleave", () => { hover = null; tip.style.display = "none"; drawChart(); });
  new ResizeObserver(() => drawChart()).observe(chart);

  const readout = el("div", { class: "readout" });
  const player = stepper(steps, show);
  ui.bar.append(player.play, player.input, ...scene.controls, readout);
  show(0);
}
