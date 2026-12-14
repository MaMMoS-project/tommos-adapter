"""Assemble viewer pages, and show progress while their data is prepared."""

import base64
import functools
import gzip
import html
import itertools
import json
import time
from collections.abc import Sequence
from importlib.resources import files

import numpy as np
from IPython import get_ipython
from IPython.display import HTML, display

GRAIN_COLORS = [
    ("#2a78d6", "#3987e5"),
    ("#eb6834", "#d95926"),
    ("#1baf7a", "#199e70"),
    ("#eda100", "#c98500"),
    ("#e87ba4", "#d55181"),
    ("#008300", "#008300"),
    ("#6250d6", "#9085e9"),
    ("#e34948", "#e66767"),
]
"""Categorical colors assigned to regions in order, each as a (light theme, dark theme) pair."""

NEUTRAL_COLOR = ("#bdbcb5", "#5a5955")
"""Gray (light theme, dark theme) pair for regions such as grain boundaries."""

THREE_VERSION = "0.187.0"
"""Version of the bundled three.js, from the npm package ``three``, in the folder ``three-<version>`` with its
MIT license."""

# By import specifier; a module comes after those it imports.
_THREE = {
    "./three.core.js": "three.core.js",
    "three": "three.module.js",
    "three/addons/controls/OrbitControls.js": "OrbitControls.js",
    "three/addons/utils/BufferGeometryUtils.js": "BufferGeometryUtils.js",
}


def pack(array: np.ndarray, dtype: str) -> str:
    """Return ``array`` as gzip-compressed, base64-encoded little-endian bytes of type ``dtype``."""
    data = np.ascontiguousarray(array, dtype=f"<{dtype}").tobytes()
    # Level 1 is several times faster than the default and compresses these arrays almost as well.
    return _compress(data, 1)


def _compress(data: bytes, level: int) -> str:
    """Return ``data`` gzip-compressed at ``level`` and base64-encoded."""
    return base64.b64encode(gzip.compress(data, compresslevel=level)).decode()


@functools.cache
def _library() -> dict[str, str]:
    """Return the bundled three.js modules, compressed, by the specifier that the viewers import them with."""
    root = files(__package__).joinpath(f"three-{THREE_VERSION}")
    # Compressed once per session, so the slowest, smallest level costs nothing noticeable.
    return {specifier: _compress(root.joinpath(name).read_bytes(), 9) for specifier, name in _THREE.items()}


def colors(names: list[str], neutral: str | Sequence[str]) -> list[tuple[str, str]]:
    """Assign region colors in fixed order, repeating after eight, and gray to the ``neutral`` region or regions."""
    neutral = (neutral,) if isinstance(neutral, str) else tuple(neutral)
    slots = itertools.cycle(GRAIN_COLORS)
    return [NEUTRAL_COLOR if name in neutral else next(slots) for name in names]


def render(scripts: list[str], data: dict, height: int) -> HTML:
    """Embed a viewer page, built from the named JavaScript files and ``data``, in an iframe."""
    root = files(__package__)
    code = "\n".join(root.joinpath(f"{name}.js").read_text() for name in scripts)
    modules = _library() | {"viewer": _compress(code.encode(), 6)}
    # Escaping every "<" keeps any string in the data from closing or opening a tag; the data goes in last so
    # that nothing in it is taken for a placeholder.
    page = (
        root.joinpath("template.html")
        .read_text()
        .replace("/*MODULES*/", json.dumps(modules))
        .replace("/*DATA*/", json.dumps(data, allow_nan=False).replace("<", "\\u003c"))
    )
    return HTML(
        f'<div><iframe srcdoc="{html.escape(page)}" style="width:100%;height:{height}px;border:0;display:block" '
        'loading="lazy"></iframe></div>'
    )


class Progress:
    """Progress bar in the Jupyter output area while a viewer is prepared; does nothing outside a kernel.

    Use as a context manager; the bar is removed on exit.
    """

    def __init__(self, title: str):
        """Reserve the output area for a progress bar headed ``title``."""
        self._title = title
        self._handle = display(HTML(""), display_id=True) if getattr(get_ipython(), "kernel", None) else None
        self._last = -1.0

    def update(self, fraction: float, detail: str = "") -> None:
        """Show ``fraction`` (0 to 1) of the work as done, with a short ``detail``; updates at most five per second."""
        now = time.monotonic()
        if now - self._last >= 0.2:
            self._last = now
            self._show(f'value="{fraction:.3f}"', detail)

    def _show(self, value: str, detail: str) -> None:
        """Show the bar with the ``value`` attribute of its ``<progress>`` element and a ``detail``."""
        if self._handle is not None:
            self._handle.update(
                HTML(
                    '<div style="font:13px system-ui,sans-serif;color:#85847e;display:flex;gap:10px;'
                    f'align-items:center">{html.escape(self._title)}'
                    f'<progress {value} style="width:200px"></progress>{html.escape(detail)}</div>'
                )
            )

    def __enter__(self) -> "Progress":
        """Show a bar that only indicates activity until the first ``update``, and return the progress bar."""
        self._show("", "")
        return self

    def __exit__(self, *exc) -> None:
        """Remove the progress bar."""
        if self._handle is not None:
            self._handle.update(HTML(""))
