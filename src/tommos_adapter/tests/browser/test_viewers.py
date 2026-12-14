"""Run the viewers in headless Chromium and check that they build and respond to the controls.

Run with ``pixi run -e browser test-browser``, after ``pixi run -e browser install-browser`` has downloaded Chromium
once. Set ``TOMMOS_ADAPTER_CHROMIUM`` to the path of a Chromium executable to use it instead.
"""

import html
import io
import os
import re

import numpy as np
import pytest

from tommos_adapter import visualization

sync_api = pytest.importorskip("playwright.sync_api")
Image = pytest.importorskip("PIL.Image")


@pytest.fixture(scope="module")
def browser():
    with sync_api.sync_playwright() as playwright:
        browser = playwright.chromium.launch(
            executable_path=os.environ.get("TOMMOS_ADAPTER_CHROMIUM"),
            # WebGL through software rendering, as there is no GPU.
            args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader"],
        )
        yield browser
        browser.close()


@pytest.fixture
def show(browser):
    """Return a function that opens a viewer's page and waits until the viewer is built."""
    page = browser.new_page(viewport={"width": 1100, "height": 650})
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.on("console", lambda message: errors.append(message.text) if message.type == "error" else None)

    def show(output):
        page.set_content(html.unescape(re.search(r'srcdoc="([^"]*)"', output.data).group(1)))
        page.wait_for_function("window.viewerReady || window.viewerError", timeout=30_000)
        assert page.evaluate("window.viewerError") is None
        page.wait_for_timeout(300)
        return page

    yield show
    page.close()
    assert errors == []


def _drawn(page) -> bool:
    """Return whether the scene shows colored regions or arrows, not only the gray box outline and axes."""
    pixels = np.asarray(Image.open(io.BytesIO(page.locator("#scene canvas").screenshot())).convert("RGB"), int)
    return np.mean(pixels.max(axis=2) - pixels.min(axis=2) > 40) > 0.002


def test_mesh(show, mesh_cube_mg):
    page = show(visualization.mesh(mesh_cube_mg))
    assert _drawn(page)
    rows = page.locator("tr.toggle")
    assert rows.count() == 4
    rows.first.click()
    assert "off" in rows.first.get_attribute("class")
    readout = page.locator(".readout")
    before = readout.inner_text()
    page.locator("input[type=range]").fill("20")
    assert readout.inner_text() != before
    assert readout.inner_text().endswith(" nm")
    page.get_by_role("button", name="wireframe").click()
    page.get_by_role("button", name="≥").click()
    page.locator("#scene canvas").hover()
    page.wait_for_timeout(200)
    assert page.locator("#scene .tip").inner_text().endswith(" nm")
    page.get_by_role("button", name="hide all").click()
    assert not _drawn(page)


def test_magnetization_of_a_state(show, drive):
    page = show(visualization.magnetization(drive[0]))
    assert _drawn(page)
    assert page.locator("input[type=range]").count() == 0
    assert page.locator("#side").count() == 0
    colorbar = page.locator("#scene .legend")
    assert not colorbar.is_visible()
    bar = page.locator("#bar").bounding_box()
    page.get_by_role("button", name="on a grid").click()
    assert colorbar.is_visible()
    assert page.locator("#bar").bounding_box() == bar


def test_arrow_coloring_is_chosen_for_each_kind_of_arrows(show, drive):
    page = show(visualization.magnetization(drive))
    select = page.locator("#bar select")
    colorbar = page.locator("#scene .legend")
    assert select.locator("option").all_inner_texts() == ["region", "mx", "my", "mz", "m∥"]
    assert select.input_value() == "0" and not colorbar.is_visible()
    select.select_option(label="mx")
    assert colorbar.is_visible() and colorbar.inner_text().startswith("mx")
    page.get_by_role("button", name="on a grid").click()
    assert select.input_value() == "4" and "along (0, 0, 1)" in colorbar.inner_text()
    page.get_by_role("button", name="one per region").click()
    assert select.input_value() == "1"


def test_magnetization_of_a_drive(show, drive):
    page = show(visualization.magnetization(drive))
    page.locator("input[type=range]").fill(str(drive.n - 1))
    B = drive.table.data["B_hysteresis"].iloc[-1]
    assert page.locator(".readout").inner_text() == f"step {drive.n - 1} of {drive.n - 1} · B = +{B:.3f} T"
    page.get_by_role("button", name="region surfaces").click()


def test_hysteresis(show, drive):
    page = show(visualization.hysteresis(drive))
    assert _drawn(page)
    readout = page.locator(".readout")
    chart = page.locator("#side svg")
    width = chart.bounding_box()["width"]
    picked = set()
    for x in (50, width - 15):
        chart.click(position={"x": x, "y": 100})
        picked.add(readout.inner_text().split(" · ")[0])
    assert picked == {"step 0 of 1", "step 1 of 1"}
    chart.click(position={"x": 50, "y": 100})
    page.get_by_role("button", name="play / pause").click()
    page.wait_for_timeout(500)
    assert readout.inner_text().startswith("step 1 of 1")
    page.get_by_role("button", name="on a grid").click()


def test_mesh_whole_tetrahedra(show, mesh_cube_mg):
    page = show(visualization.mesh(mesh_cube_mg))
    whole = page.get_by_role("button", name="whole tetrahedra")
    assert not whole.is_visible()
    page.get_by_role("button", name="wireframe").click()
    assert whole.is_visible()
    assert "on" in whole.get_attribute("class")
    page.locator("tr.toggle").first.click()
    page.locator("input[type=range]").fill("60")
    assert _drawn(page)
    whole.click()
    assert "on" not in whole.get_attribute("class")
    page.locator("input[type=range]").fill("70")
    page.get_by_role("button", name="wireframe").click()
    assert not whole.is_visible()
    page.get_by_role("button", name="wireframe").click()
    assert "on" in whole.get_attribute("class")


def test_grid_arrows_stay_visible_after_hiding_all_regions(show, mesh_cube_mg):
    # Away from the origin, where arrows of hidden regions collapse to.
    mesh_cube_mg.points += 200
    mesh_cube_mg.cell_data["Ms"] = np.ones(mesh_cube_mg.n_cells)
    mesh_cube_mg.point_data["m"] = np.tile([0.0, 0.0, 1.0], (mesh_cube_mg.n_points, 1))
    page = show(visualization.magnetization(mesh_cube_mg))
    page.get_by_role("button", name="region surfaces").click()
    page.get_by_role("button", name="hide all").click()
    page.get_by_role("button", name="on a grid").click()
    assert not _drawn(page)
    page.get_by_role("button", name="show all").click()
    assert _drawn(page)
