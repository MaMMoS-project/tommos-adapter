import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

const DATA = JSON.parse(document.getElementById("data").textContent);
const DARK = document.documentElement.classList.contains("dark");
const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const color = (pair) => pair[DARK ? 1 : 0];
THREE.Object3D.DEFAULT_UP.set(0, 0, 1);

/** Format ``x`` with three decimals and a plus or minus sign. */
const signed = (x) => `${x >= 0 ? "+" : "−"}${Math.abs(x).toFixed(3)}`;

/** Decode a base64 string of gzip-compressed bytes into a typed array. */
async function unpack(b64, Type) {
  const bytes = Uint8Array.from(atob(b64), (c) => c.charCodeAt(0));
  const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"));
  return new Type(await new Response(stream).arrayBuffer());
}

/** Create an element with attributes and children. */
function el(tag, attrs = {}, ...children) {
  const svg = ["svg", "path", "line", "circle", "text"].includes(tag);
  const node = svg ? document.createElementNS("http://www.w3.org/2000/svg", tag) : document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
    else node.setAttribute(k, v);
  }
  node.append(...children);
  return node;
}

/** Build the page skeleton: scene, optional side panel and control bar. */
function layout(hint, withSide = true) {
  const scene = el("div", { id: "scene" }, el("div", { class: "hint" }, hint));
  const side = el("div", { id: "side" });
  const bar = el("div", { id: "bar" });
  document.body.append(el("div", { id: "main" }, scene, ...(withSide ? [side] : [])), bar);
  return { scene, side, bar };
}

/** A three.js scene with orbit controls that renders only when something changed. */
function makeViewer(container, extent, center) {
  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  container.prepend(renderer.domElement);
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(30, 1, extent / 100, extent * 100);
  const dir = new THREE.Vector3(1.6, -2.2, 1.3).normalize();
  camera.position.copy(center).addScaledVector(dir, extent * 2.6);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.target.copy(center);
  controls.enableDamping = true;
  controls.dampingFactor = 0.12;
  controls.update();
  scene.add(new THREE.HemisphereLight(0xffffff, DARK ? 0x303030 : 0x8a8a8a, 2.2));
  const sun = new THREE.DirectionalLight(0xffffff, 1.6);
  sun.position.set(0.5, -0.8, 1);
  camera.add(sun);
  scene.add(camera);

  const gizmo = makeGizmo();
  let dirty = true;
  const request = () => { dirty = true; };
  controls.addEventListener("change", request);
  new ResizeObserver(() => {
    const { width, height } = container.getBoundingClientRect();
    if (!width || !height) return;
    renderer.setSize(width, height);
    camera.aspect = width / Math.max(height, 1);
    camera.updateProjectionMatrix();
    request();
  }).observe(container);
  renderer.setAnimationLoop(() => {
    if (!controls.update() && !dirty) return;
    const { width, height } = renderer.domElement.getBoundingClientRect();
    if (!width || !height) return;
    dirty = false;
    renderer.setScissorTest(false);
    renderer.setViewport(0, 0, width, height);
    renderer.render(scene, camera);
    const s = Math.min(90, height / 3);
    renderer.setScissorTest(true);
    renderer.setScissor(width - s - 6, 6, s, s);
    renderer.setViewport(width - s - 6, 6, s, s);
    gizmo.camera.position.copy(camera.position).sub(controls.target).setLength(4);
    gizmo.camera.lookAt(0, 0, 0);
    // Drawn over the scene: only the depth is cleared, not the colors behind the axes.
    renderer.autoClear = false;
    renderer.clearDepth();
    renderer.render(gizmo.scene, gizmo.camera);
    renderer.autoClear = true;
  });
  return { renderer, scene, camera, request };
}

/** A small x/y/z axis triad rendered in the corner. */
function makeGizmo() {
  const scene = new THREE.Scene();
  const camera = new THREE.OrthographicCamera(-1.6, 1.6, 1.6, -1.6, 0.1, 10);
  const ink = css("--text-2");
  const axes = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
  for (const [i, a] of axes.entries()) {
    const v = new THREE.Vector3(...a);
    scene.add(new THREE.ArrowHelper(v, new THREE.Vector3(), 1, ink, 0.25, 0.14));
    const canvas = Object.assign(document.createElement("canvas"), { width: 64, height: 64 });
    const ctx = canvas.getContext("2d");
    ctx.fillStyle = ink;
    ctx.font = "600 40px system-ui, sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText("xyz"[i], 32, 34);
    const sprite = new THREE.Sprite(new THREE.SpriteMaterial({ map: new THREE.CanvasTexture(canvas) }));
    sprite.scale.setScalar(0.5);
    sprite.position.copy(v).multiplyScalar(1.35);
    scene.add(sprite);
  }
  return { scene, camera };
}

/** Outline of an axis-aligned box. */
function boxLines(lo, hi, colorHex, opacity = 1) {
  const size = new THREE.Vector3().subVectors(hi, lo);
  const geometry = new THREE.EdgesGeometry(new THREE.BoxGeometry(size.x, size.y, size.z));
  const lines = new THREE.LineSegments(
    geometry, new THREE.LineBasicMaterial({ color: colorHex, transparent: opacity < 1, opacity }));
  lines.position.addVectors(lo, hi).multiplyScalar(0.5);
  return lines;
}

/** An integer slider; ``onInput`` runs on every change, also while dragging. */
function slider(min, max, value, onInput) {
  const input = el("input", { type: "range", min, max, step: 1, value });
  const paint = () => input.style.setProperty(
    "--fill", `${(100 * (input.value - input.min)) / Math.max(input.max - input.min, 1)}%`);
  input.addEventListener("input", () => { paint(); onInput(Number(input.value)); });
  const set = (v) => { input.value = v; paint(); onInput(Number(input.value)); };
  paint();
  return { input, set };
}

/** A row of mutually exclusive buttons. */
function segmented(labels, active, onSelect) {
  const box = el("div", { class: "seg" });
  const buttons = labels.map((label, i) => el("button", {
    onclick: () => { buttons.forEach((b, j) => b.classList.toggle("on", i === j)); onSelect(i); },
  }, label));
  buttons[active].classList.add("on");
  box.append(...buttons);
  return box;
}

/** A button that switches something on and off. */
function toggle(label, on, onChange) {
  const button = el("button", {
    class: on ? "on" : "",
    onclick: () => { on = !on; button.classList.toggle("on", on); onChange(on); },
  }, label);
  return el("div", { class: "seg" }, button);
}

/** Table rows, one per region, that hide or show the region when clicked, and show all / hide all buttons. */
function regionToggles(names, colors, onChange) {
  const shown = names.map(() => true);
  const set = (gs, on) => {
    for (const g of gs) { shown[g] = on; rows[g].classList.toggle("off", !on); }
    onChange(shown);
  };
  const rows = names.map((name, g) => el("tr", {
    class: "toggle", title: "click to hide or show", onclick: () => set([g], !shown[g]),
  }, el("td", {}, el("span", { class: "sw", style: `background:${color(colors[g])};margin-right:8px` }), name)));
  const all = names.map((_, g) => g);
  const buttons = el("div", { class: "seg", style: "align-self:flex-start" },
    el("button", { onclick: () => set(all, true) }, "show all"),
    el("button", { onclick: () => set(all, false) }, "hide all"));
  return { rows, buttons };
}

/** A step slider with a play button; ``onStep`` runs for every step shown. */
function stepper(steps, onStep) {
  let step = 0;
  const input = slider(0, steps - 1, 0, (i) => { step = i; onStep(i); });
  const icons = { play: "M2 1l9 5-9 5z", pause: "M2 1h3v10H2zM7 1h3v10H7z" };
  const iconPath = el("path", { d: icons.play });
  let timer = null;
  const stop = () => { clearInterval(timer); timer = null; iconPath.setAttribute("d", icons.play); };
  const play = el("button", { class: "icon", title: "play / pause", onclick: () => {
    if (timer) return stop();
    if (step === steps - 1) input.set(0);
    iconPath.setAttribute("d", icons.pause);
    timer = setInterval(() => (step < steps - 1 ? input.set(step + 1) : stop()), 70);
  } }, el("svg", { viewBox: "0 0 12 12" }, iconPath));
  input.input.addEventListener("pointerdown", stop);
  return { play, input: input.input, set: input.set, stop };
}
