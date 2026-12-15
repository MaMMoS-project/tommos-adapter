// Region surfaces with one magnetization arrow per region or arrows on a grid, shared by the magnetization views.
import { mergeGeometries } from "three/addons/utils/BufferGeometryUtils.js";

/**
 * Build the 3D scene in ``ui.scene``; ``show(i)`` displays step ``i`` and ``setShown(shown)`` hides regions.
 * ``controls`` choose the arrows and their coloring, and show or hide the region surfaces.
 */
async function magnetScene(ui, D) {
  const nRegions = D.names.length;
  const [points, faces, faceRegion, means, samples, sampleRegion, local] = await Promise.all([
    unpack(D.points, Float32Array), unpack(D.faces, Uint32Array), unpack(D.face_region, Uint16Array),
    unpack(D.means, Float32Array), unpack(D.samples, Float32Array), unpack(D.sample_region, Uint16Array),
    unpack(D.m_samples, Int8Array)]);
  const nSamples = samples.length / 3;
  const steps = means.length / (3 * nRegions);

  // Region surfaces: translucent faceted bodies with crisp edges, sharing one position buffer.
  const position = new THREE.BufferAttribute(points, 3);
  const byRegion = Array.from({ length: nRegions }, () => []);
  for (let f = 0; f < faceRegion.length; f++) {
    byRegion[faceRegion[f]].push(faces[3 * f], faces[3 * f + 1], faces[3 * f + 2]);
  }
  const surfaces = new THREE.Group();
  const bodies = byRegion.map((index, g) => {
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute("position", position);
    geometry.setIndex(index);
    const c = color(D.colors[g]);
    const body = new THREE.Group();
    body.add(new THREE.Mesh(geometry, new THREE.MeshStandardMaterial({
      color: c, transparent: true, opacity: 0.16, depthWrite: false, flatShading: true, side: THREE.DoubleSide,
    })));
    body.add(new THREE.LineSegments(new THREE.EdgesGeometry(geometry, 25),
      new THREE.LineBasicMaterial({ color: c, transparent: true, opacity: 0.75 })));
    surfaces.add(body);
    return body;
  });
  const bounds = new THREE.Box3().setFromBufferAttribute(position);
  const size = bounds.getSize(new THREE.Vector3());
  const view = makeViewer(ui.scene, size.length(), bounds.getCenter(new THREE.Vector3()));
  view.scene.add(surfaces, boxLines(bounds.min, bounds.max, css("--text-3"), 0.35));

  // Unit arrow along +y from -0.5 to 0.5, instanced for every vector.
  const shaft = new THREE.CylinderGeometry(0.045, 0.045, 0.68, 16).translate(0, -0.16, 0);
  const head = new THREE.ConeGeometry(0.11, 0.32, 24).translate(0, 0.34, 0);
  const arrow = mergeGeometries([shaft, head]);
  const material = new THREE.MeshStandardMaterial({ roughness: 0.45, metalness: 0.05 });
  const yAxis = new THREE.Vector3(0, 1, 0);
  const matrix = new THREE.Matrix4();
  const hidden = new THREE.Matrix4().makeScale(0, 0, 0);
  const quat = new THREE.Quaternion();
  const scale = new THREE.Vector3();
  const place = (mesh, i, at, vector, length, width) => {
    const len = vector.length();
    quat.setFromUnitVectors(yAxis, len > 1e-9 ? vector.clone().divideScalar(len) : yAxis);
    mesh.setMatrixAt(i, matrix.compose(at, quat, scale.set(width, length * len, width)));
  };

  // Instances move after the first frame, which three.js does not track when culling, so they are never culled.
  const meanArrows = new THREE.InstancedMesh(arrow, material, nRegions);
  meanArrows.frustumCulled = false;
  const regionColors = D.colors.map((c) => new THREE.Color(color(c)));
  const centers = D.centers.map((p) => new THREE.Vector3(...p));
  const meanLength = 0.3 * Math.max(size.x, size.y, size.z);

  const localArrows = new THREE.InstancedMesh(arrow, material, Math.max(nSamples, 1));
  localArrows.count = nSamples;
  localArrows.frustumCulled = false;
  const positions = Array.from({ length: nSamples }, (_, i) => new THREE.Vector3().fromArray(samples, 3 * i));
  const localLength = 0.9 * D.spacing;
  localArrows.visible = false;
  // Arrows are colored by region or, on a diverging blue - gray - red scale, by a magnetization component.
  const poles = [new THREE.Color("#2a78d6"), new THREE.Color(DARK ? "#77766f" : "#a3a29c"), new THREE.Color("#e34948")];
  const diverging = (t) => (t < 0 ? poles[1].clone().lerp(poles[0], -t) : poles[1].clone().lerp(poles[2], t));
  const coloring = [
    { name: "region", direction: null },
    { name: "mx", label: "m<sub>x</sub>", direction: new THREE.Vector3(1, 0, 0) },
    { name: "my", label: "m<sub>y</sub>", direction: new THREE.Vector3(0, 1, 0) },
    { name: "mz", label: "m<sub>z</sub>", direction: new THREE.Vector3(0, 0, 1) },
  ];
  if (D.axis) {
    const along = D.axis.map((x) => +x.toFixed(3)).join(", ");
    coloring.push({ name: "m∥", label: `m<sub>∥</sub> along (${along})`, direction: new THREE.Vector3(...D.axis) });
  }
  // The coloring chosen for each kind of arrows: by region for one arrow per region, by a component on the grid.
  const choice = [0, coloring.length - 1];
  let mode = 0;
  meanArrows.setColorAt(0, poles[1]);
  localArrows.setColorAt(0, poles[1]);
  view.scene.add(meanArrows, localArrows);

  let step = 0;
  let shown = D.names.map(() => true);
  const vec = new THREE.Vector3();
  const mean = (i, g) => vec.fromArray(means, 3 * (i * nRegions + g));

  /** Show step ``i``. */
  function show(i) {
    step = i;
    const direction = coloring[choice[mode]].direction;
    const paint = (mesh, k, g, v) => mesh.setColorAt(k, direction ? diverging(v.dot(direction)) : regionColors[g]);
    for (let g = 0; g < nRegions; g++) {
      if (!shown[g]) { meanArrows.setMatrixAt(g, hidden); continue; }
      place(meanArrows, g, centers[g], mean(i, g), meanLength, meanLength);
      paint(meanArrows, g, g, vec);
    }
    for (let p = 0; p < nSamples; p++) {
      if (!shown[sampleRegion[p]]) { localArrows.setMatrixAt(p, hidden); continue; }
      const o = 3 * (i * nSamples + p);
      vec.set(local[o] / 127, local[o + 1] / 127, local[o + 2] / 127);
      place(localArrows, p, positions[p], vec, localLength, localLength);
      paint(localArrows, p, sampleRegion[p], vec);
    }
    for (const mesh of [meanArrows, localArrows]) {
      mesh.instanceMatrix.needsUpdate = true;
      mesh.instanceColor.needsUpdate = true;
    }
    view.request();
  }

  /** Hide the regions whose entry in ``flags`` is false. */
  function setShown(flags) {
    shown = flags;
    bodies.forEach((body, g) => { body.visible = shown[g]; });
    show(step);
  }

  // An overlay in the scene, so that showing it moves none of the controls.
  const colorbar = el("div", { class: "legend", style: "display:none;position:absolute;left:12px;top:10px" },
    el("span", {}, "−1",
      el("span", { class: "sw", style: `width:90px;background:linear-gradient(to right,${
        poles.map((c) => `#${c.getHexString()}`).join(",")})` }),
      "+1"));
  // Inline, so that the legend's flex gap does not separate a subscript from its symbol.
  const label = el("span", { style: "display:inline" });
  colorbar.firstChild.prepend(label);
  ui.scene.append(colorbar);
  const select = el("select", { title: "color of the arrows" },
    ...coloring.map((c, k) => el("option", { value: k }, c.name)));

  /** Show the coloring chosen for the current kind of arrows, with its color bar. */
  function applyColoring() {
    const chosen = coloring[choice[mode]];
    select.value = choice[mode];
    colorbar.style.display = chosen.direction ? "flex" : "none";
    label.innerHTML = chosen.label ?? "";
    show(step);
  }
  select.addEventListener("change", () => { choice[mode] = Number(select.value); applyColoring(); });
  const arrows = segmented(["one per region", "on a grid"], 0, (m) => {
    mode = m;
    meanArrows.visible = m === 0;
    localArrows.visible = m === 1;
    applyColoring();
  });
  const surfaceSwitch = toggle("region surfaces", true, (on) => { surfaces.visible = on; view.request(); });
  const controls = [
    el("div", { class: "group" }, "arrows", arrows),
    el("div", { class: "group" }, "color", select),
    surfaceSwitch,
  ];
  return { steps, mean, show, setShown, controls };
}
