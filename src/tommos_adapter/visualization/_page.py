"""Assemble viewer pages, and show progress while their data is prepared."""

import base64
import gzip
import html
import itertools
import json
import time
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
"""Categorical colours assigned to regions in order, each as a (light theme, dark theme) pair."""

NEUTRAL_COLOR = ("#bdbcb5", "#5a5955")
"""Grey (light theme, dark theme) pair for regions such as grain boundaries."""


def pack(array: np.ndarray, dtype: str) -> str:
    """Return ``array`` as gzip-compressed, base64-encoded little-endian bytes of type ``dtype``."""
    data = np.ascontiguousarray(array, dtype=f"<{dtype}").tobytes()
    # Level 1 is several times faster than the default and compresses these arrays almost as well.
    return base64.b64encode(gzip.compress(data, compresslevel=1)).decode()


def colors(names: list[str], neutral: tuple[str, ...]) -> list[tuple[str, str]]:
    """Assign region colours in fixed order, repeating after eight, and grey to the ``neutral`` regions."""
    slots = itertools.cycle(GRAIN_COLORS)
    return [NEUTRAL_COLOR if name in neutral else next(slots) for name in names]


def render(scripts: list[str], data: dict, height: int) -> HTML:
    """Embed a viewer page, built from the named JavaScript files and ``data``, in an iframe."""
    root = files(__package__)
    code = "\n".join(root.joinpath(f"{name}.js").read_text() for name in scripts)
    # Escaping every "<" keeps any string in the data from closing or opening a tag; the data goes in last so
    # that nothing in it is taken for a placeholder.
    page = (
        root.joinpath("template.html")
        .read_text()
        .replace("/*CODE*/", code)
        .replace("/*DATA*/", json.dumps(data).replace("<", "\\u003c"))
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
        """Show an empty progress bar headed ``title``."""
        self._title = title
        self._handle = display(HTML(""), display_id=True) if getattr(get_ipython(), "kernel", None) else None
        self._last = -1.0

    def update(self, fraction: float, detail: str = "") -> None:
        """Show ``fraction`` (0 to 1) of the work as done, with a short ``detail``; updates at most five per second."""
        now = time.monotonic()
        if self._handle is None or now - self._last < 0.2:
            return
        self._last = now
        self._handle.update(
            HTML(
                '<div style="font:13px system-ui,sans-serif;color:#85847e;display:flex;gap:10px;align-items:center">'
                f"{html.escape(self._title)}"
                f'<progress value="{fraction:.3f}" style="width:200px"></progress>{html.escape(detail)}</div>'
            )
        )

    def __enter__(self) -> "Progress":
        """Return the progress bar."""
        self.update(0)
        return self

    def __exit__(self, *exc) -> None:
        """Remove the progress bar."""
        if self._handle is not None:
            self._handle.update(HTML(""))
