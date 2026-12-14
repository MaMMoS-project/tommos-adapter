// Magnetization of one state, or of every step of a drive with a slider.
{
  const multi = DATA.names.length > 1;
  const ui = layout("drag to rotate · scroll to zoom · right-drag to pan", multi);
  const scene = await magnetScene(ui, DATA);

  if (multi) {
    const regions = regionToggles(DATA.names.map((s) => s.replaceAll("_", " ")), DATA.colors, scene.setShown);
    ui.side.append(
      el("div", { class: "title" }, "Regions"),
      el("table", {}, ...regions.rows),
      regions.buttons,
    );
  }

  const readout = el("div", { class: "readout" });
  if (scene.steps > 1) {
    const player = stepper(scene.steps, (i) => {
      scene.show(i);
      const label = DATA.labels ? [" · ", el("b", {}, DATA.labels[i])] : [];
      readout.replaceChildren(`step ${i} of ${scene.steps - 1}`, ...label);
    });
    ui.bar.append(player.play, player.input, ...scene.controls, readout);
    player.set(0);
  } else {
    ui.bar.append(...scene.controls);
    scene.show(0);
  }
}
