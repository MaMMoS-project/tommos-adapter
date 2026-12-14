// Cut a tetrahedral mesh with an axis-aligned plane; regions can be hidden from the legend.
{
  const lo = DATA.lo;
  const hi = DATA.hi;
  const [points, tets, mat, faces, owner, other] = await Promise.all([
    unpack(DATA.points, Float32Array), unpack(DATA.tets, Uint32Array), unpack(DATA.mat, Uint16Array),
    unpack(DATA.faces, Uint32Array), unpack(DATA.owner, Uint16Array), unpack(DATA.other, Uint16Array)]);
  const names = DATA.names.map((s) => s.replaceAll("_", " "));
  const multi = names.length > 1;
  // Indexed by material id; id 0 stands for the outside of the mesh and is never shown.
  const rgb = [[0, 0, 0], ...DATA.colors.map((c) => new THREE.Color(color(c)).toArray())];
  const visible = new Uint8Array(rgb.length).fill(1);
  visible[0] = 0;
  const STEPS = 100;
  const SHADE = [0.84, 0.74, 0.94];
  const EDGES = [[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]];
  const nTets = mat.length;

  const ui = layout("drag to rotate · scroll to zoom · right-drag to pan", multi);
  const loV = new THREE.Vector3(...lo);
  const hiV = new THREE.Vector3(...hi);
  const extent = hiV.distanceTo(loV);
  const view = makeViewer(ui.scene, extent, new THREE.Vector3().addVectors(loV, hiV).multiplyScalar(0.5));
  view.scene.add(boxLines(loV, hiV, css("--text-3"), 0.6));
  const group = new THREE.Group();
  view.scene.add(group);

  let axis = 2;
  let kept = STEPS / 2;
  let sign = 1; // 1 keeps the low side of the cut plane, -1 the high side
  let wireframe = false;
  let wholeTets = true; // with the wireframe, show the tetrahedra on the kept side whole instead of cutting them

  /**
   * Tetrahedra that may cross the plane at each slider position along ``a``, as offsets into a flat list.
   * Built once per axis, so that a slider move visits only the tetrahedra near the plane.
   */
  const buckets = [];
  function crossing(a) {
    if (buckets[a]) return buckets[a];
    const span = hi[a] - lo[a] || 1;
    const first = new Int32Array(nTets);
    const last = new Int32Array(nTets);
    const start = new Uint32Array(STEPS + 2);
    for (let t = 0; t < nTets; t++) {
      let min = Infinity;
      let max = -Infinity;
      for (let k = 0; k < 4; k++) {
        const x = points[3 * tets[4 * t + k] + a];
        if (x < min) min = x;
        if (x > max) max = x;
      }
      first[t] = Math.max(0, Math.floor(((min - lo[a]) / span) * STEPS));
      last[t] = Math.min(STEPS, Math.ceil(((max - lo[a]) / span) * STEPS));
      for (let k = first[t]; k <= last[t]; k++) start[k + 1]++;
    }
    for (let k = 0; k <= STEPS; k++) start[k + 1] += start[k];
    const list = new Uint32Array(start[STEPS + 1]);
    const fill = start.slice(0, STEPS + 1);
    for (let t = 0; t < nTets; t++) for (let k = first[t]; k <= last[t]; k++) list[fill[k]++] = t;
    buckets[a] = { start, list };
    return buckets[a];
  }

  /**
   * The tetrahedron across each face ``4 t + k`` (opposite corner ``k`` of tetrahedron ``t``), or -1, the
   * center of each tetrahedron, and room for a list of faces. Built once, when first needed.
   */
  let adjacency = null;
  function neighbors() {
    if (adjacency) return adjacency;
    const nPoints = points.length / 3;
    const low = new Uint32Array(4 * nTets);
    const key = new Float64Array(4 * nTets);
    const start = new Uint32Array(nPoints + 1);
    const center = new Float32Array(3 * nTets);
    for (let t = 0; t < nTets; t++) {
      for (let k = 0; k < 4; k++) {
        const a = tets[4 * t + ((k + 1) & 3)];
        const b = tets[4 * t + ((k + 2) & 3)];
        const c = tets[4 * t + ((k + 3) & 3)];
        const min = Math.min(a, b, c);
        const max = Math.max(a, b, c);
        low[4 * t + k] = min;
        key[4 * t + k] = (a + b + c - min - max) * nPoints + max;
        start[min + 1]++;
        for (let x = 0; x < 3; x++) center[3 * t + x] += points[3 * tets[4 * t + k] + x] / 4;
      }
    }
    for (let p = 0; p < nPoints; p++) start[p + 1] += start[p];
    // Faces grouped by their lowest point; the two sides of a face share that group and their other two points.
    const byLow = new Uint32Array(4 * nTets);
    const fill = start.slice(0, nPoints);
    for (let f = 0; f < 4 * nTets; f++) byLow[fill[low[f]]++] = f;
    const across = new Int32Array(4 * nTets).fill(-1);
    for (let p = 0; p < nPoints; p++) {
      for (let i = start[p]; i < start[p + 1]; i++) {
        const f = byLow[i];
        if (across[f] >= 0) continue;
        for (let j = i + 1; j < start[p + 1]; j++) {
          const g = byLow[j];
          if (key[g] === key[f]) { across[f] = g >> 2; across[g] = f >> 2; break; }
        }
      }
    }
    adjacency = { across, center, shown: new Uint32Array(4 * nTets) };
    return adjacency;
  }

  let region = new Uint16Array(0);

  /** Rebuild the surface of the visible regions on the kept side of the cut plane. */
  function update() {
    group.children.forEach((m) => { m.geometry.dispose(); m.material.dispose(); });
    group.clear();
    const at = lo[axis] + (kept / STEPS) * (hi[axis] - lo[axis]);
    // A plane exactly through mesh nodes would leave holes where tetrahedron faces lie in it.
    const c = at - 1e-6 * extent;
    const whole = wireframe && wholeTets;
    const { start, list } = whole ? {} : crossing(axis);
    const { across, center, shown } = whole ? neighbors() : {};
    let nShown = 0;
    if (whole) {
      // The visible tetrahedra with their center on the kept side; only faces between them and the rest are seen.
      for (let t = 0; t < nTets; t++) {
        if (!visible[mat[t]] || sign * (center[3 * t + axis] - c) > 0) continue;
        for (let f = 4 * t; f < 4 * t + 4; f++) {
          const n = across[f];
          if (n < 0 || !visible[mat[n]] || sign * (center[3 * n + axis] - c) > 0) shown[nShown++] = f;
        }
      }
    }
    // Each face or cross-section gives a polygon of at most four corners: two triangles, four edges.
    const maxPolygons = whole ? nShown : owner.length + start[kept + 1] - start[kept];
    const position = new Float32Array(18 * maxPolygons);
    const colors = new Float32Array(18 * maxPolygons);
    region = new Uint16Array(2 * maxPolygons);
    const lines = wireframe ? new Float32Array(24 * maxPolygons) : null;
    let nTriangles = 0;
    let nLines = 0;
    const poly = new Float64Array(12);
    let corners = 0;

    /** Add the polygon in ``poly`` as a triangle fan; unlit, with a fixed shade per orientation for depth. */
    function add(id, cut) {
      if (corners < 3) return;
      let shade = 1;
      if (!cut) {
        const [ax, ay, az] = [poly[3] - poly[0], poly[4] - poly[1], poly[5] - poly[2]];
        const [bx, by, bz] = [poly[6] - poly[0], poly[7] - poly[1], poly[8] - poly[2]];
        const [nx, ny, nz] = [ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx];
        const norm2 = nx * nx + ny * ny + nz * nz || 1;
        shade = (nx * nx * SHADE[0] + ny * ny * SHADE[1] + nz * nz * SHADE[2]) / norm2;
      }
      const [r, g, b] = rgb[id];
      for (let k = 1; k < corners - 1; k++) {
        position.set(poly.subarray(0, 3), 9 * nTriangles);
        position.set(poly.subarray(3 * k, 3 * k + 6), 9 * nTriangles + 3);
        for (let v = 0; v < 9; v += 3) {
          colors[9 * nTriangles + v] = r * shade;
          colors[9 * nTriangles + v + 1] = g * shade;
          colors[9 * nTriangles + v + 2] = b * shade;
        }
        region[nTriangles++] = id;
      }
      if (lines) {
        for (let k = 0; k < corners; k++) {
          const j = (k + 1) % corners;
          lines.set(poly.subarray(3 * k, 3 * k + 3), 6 * nLines);
          lines.set(poly.subarray(3 * j, 3 * j + 3), 6 * nLines + 3);
          nLines++;
        }
      }
    }

    /** Put the corner of ``poly`` where the edge from point ``i`` to point ``j`` crosses the plane. */
    function crossingPoint(i, j, di, dj) {
      const f = di / (di - dj);
      for (let k = 0; k < 3; k++) {
        poly[3 * corners + k] = points[3 * i + k] + (points[3 * j + k] - points[3 * i + k]) * f;
      }
      corners++;
    }

    /** One step of clipping a polygon to the kept side: keep corner ``i``, and add where edge ``i``-``j`` crosses. */
    function clipEdge(i, j, di, dj) {
      if (di <= 0) {
        for (let x = 0; x < 3; x++) poly[3 * corners + x] = points[3 * i + x];
        corners++;
      }
      if ((di <= 0) !== (dj <= 0)) crossingPoint(i, j, di, dj);
    }

    if (whole) {
      for (let n = 0; n < nShown; n++) {
        const f = shown[n];
        corners = 3;
        for (let k = 1; k < 4; k++) {
          const i = 3 * tets[(f & ~3) + ((f + k) & 3)];
          poly.set(points.subarray(i, i + 3), 3 * k - 3);
        }
        add(mat[f >> 2], false);
      }
    } else {
      // Outer surface and interfaces: each face is stored once per side and drawn from its visible side.
      for (let f = 0; f < owner.length; f++) {
        if (!visible[owner[f]] || visible[other[f]]) continue;
        // Scalars rather than small arrays: this loop runs over every exposed face on each update.
        const v0 = faces[3 * f];
        const v1 = faces[3 * f + 1];
        const v2 = faces[3 * f + 2];
        const d0 = sign * (points[3 * v0 + axis] - c);
        const d1 = sign * (points[3 * v1 + axis] - c);
        const d2 = sign * (points[3 * v2 + axis] - c);
        if (d0 > 0 && d1 > 0 && d2 > 0) continue;
        // Clip the triangle to the kept side of the plane.
        corners = 0;
        clipEdge(v0, v1, d0, d1);
        clipEdge(v1, v2, d1, d2);
        clipEdge(v2, v0, d2, d0);
        add(owner[f], false);
      }

      // Cut face: the cross-section of every visible tetrahedron that the plane passes through.
      const [u, w] = [(axis + 1) % 3, (axis + 2) % 3];
      for (let n = start[kept]; n < start[kept + 1]; n++) {
        const t = list[n];
        if (!visible[mat[t]]) continue;
        const v = [tets[4 * t], tets[4 * t + 1], tets[4 * t + 2], tets[4 * t + 3]];
        const d = v.map((i) => sign * (points[3 * i + axis] - c));
        if (d.every((x) => x <= 0) || d.every((x) => x > 0)) continue;
        corners = 0;
        for (const [i, j] of EDGES) if ((d[i] <= 0) !== (d[j] <= 0)) crossingPoint(v[i], v[j], d[i], d[j]);
        // Four crossing points form a quadrilateral; order them around their center.
        if (corners === 4) {
          let mu = 0;
          let mw = 0;
          for (let k = 0; k < 4; k++) { mu += poly[3 * k + u] / 4; mw += poly[3 * k + w] / 4; }
          const order = [0, 1, 2, 3].sort((p, q) => Math.atan2(poly[3 * p + w] - mw, poly[3 * p + u] - mu)
            - Math.atan2(poly[3 * q + w] - mw, poly[3 * q + u] - mu));
          poly.set(order.flatMap((k) => Array.from(poly.subarray(3 * k, 3 * k + 3))));
        }
        add(mat[t], true);
      }
    }

    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute("position", new THREE.BufferAttribute(position.subarray(0, 9 * nTriangles), 3));
    geometry.setAttribute("color", new THREE.BufferAttribute(colors.subarray(0, 9 * nTriangles), 3));
    group.add(new THREE.Mesh(geometry, new THREE.MeshBasicMaterial({
      vertexColors: true, side: THREE.DoubleSide, polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1,
    })));
    if (lines) {
      const edges = new THREE.BufferGeometry();
      edges.setAttribute("position", new THREE.BufferAttribute(lines.subarray(0, 6 * nLines), 3));
      group.add(new THREE.LineSegments(edges, new THREE.LineBasicMaterial({
        color: css("--ink"), transparent: true, opacity: 0.35,
      })));
    }
    const keptLo = [...lo];
    const keptHi = [...hi];
    (sign > 0 ? keptHi : keptLo)[axis] = at;
    group.add(boxLines(new THREE.Vector3(...keptLo), new THREE.Vector3(...keptHi), css("--ink")));
    const offset = `${(at * DATA.scale).toFixed(1)} ${DATA.unit}`;
    readout.innerHTML = `<b>${"xyz"[axis]} ${sign > 0 ? "≤" : "≥"} ${offset}</b>`;
    view.request();
  }

  // Hovering over a face names the region below the pointer; one raycast per frame at most.
  const tip = el("div", { class: "tip" });
  ui.scene.append(tip);
  const ray = new THREE.Raycaster();
  let pending = null;
  view.renderer.domElement.addEventListener("pointermove", (event) => {
    if (pending === null) requestAnimationFrame(() => { hover(pending); pending = null; });
    pending = event;
  });
  /** Show the region and position under the pointer in the tooltip, or hide it when there is none. */
  function hover(event) {
    const r = event.target.getBoundingClientRect();
    const ndc = new THREE.Vector2(((event.clientX - r.left) / r.width) * 2 - 1,
      -((event.clientY - r.top) / r.height) * 2 + 1);
    ray.setFromCamera(ndc, view.camera);
    const hit = event.buttons ? undefined : ray.intersectObject(group.children[0])[0];
    if (!hit) { tip.style.display = "none"; return; }
    const p = hit.point;
    const coordinates = [p.x, p.y, p.z].map((x) => (x * DATA.scale).toFixed(1)).join(", ");
    tip.textContent = `${names[region[hit.faceIndex] - 1]} · (${coordinates}) ${DATA.unit}`;
    const [left, top] = [event.clientX - r.left + 14, event.clientY - r.top + 10];
    Object.assign(tip.style, { display: "block", left: `${left}px`, top: `${top}px` });
  }
  view.renderer.domElement.addEventListener("pointerleave", () => { tip.style.display = "none"; });

  // Side panel: legend and volume fractions; clicking a row hides or shows that region.
  if (multi) {
    const regions = regionToggles(names, DATA.colors, (shown) => {
      shown.forEach((on, g) => { visible[g + 1] = on; });
      update();
    });
    regions.rows.forEach((row, g) => row.append(el("td", {}, `${(100 * DATA.fractions[g]).toFixed(1)} %`)));
    ui.side.append(
      el("div", { class: "title" }, "Material regions"),
      el("table", {}, el("tr", {}, el("th", {}, "region"), el("th", {}, "volume fraction")), ...regions.rows),
      regions.buttons,
    );
  }

  const readout = el("div", { class: "readout" });
  const cutSlider = slider(0, STEPS, kept, (k) => { kept = k; update(); });
  const axes = segmented(["x", "y", "z"], axis, (a) => { axis = a; update(); });
  const side = segmented(["≤", "≥"], 0, (i) => { sign = i ? -1 : 1; update(); });
  const wholeToggle = toggle("whole tetrahedra", wholeTets, (on) => { wholeTets = on; update(); });
  wholeToggle.style.display = "none";
  const wires = toggle("wireframe", wireframe, (on) => {
    wireframe = on;
    wholeToggle.style.display = on ? "" : "none";
    // Switching the wireframe on also switches whole tetrahedra on, which updates the view.
    if (on && !wholeTets) wholeToggle.firstChild.click();
    else update();
  });
  ui.bar.append(el("span", { class: "sub" }, "cut normal"), axes, side, cutSlider.input, wires, wholeToggle, readout);
  update();
}
