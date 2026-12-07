"""Єдиний стиль рисунків для записки, графічних аркушів і презентації."""
import re

import matplotlib
import matplotlib.text

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

COLORS = {"blue": "#1f4e9c", "red": "#c0392b", "green": "#1e8449", "orange": "#d68910",
          "gray": "#566573", "purple": "#7d3c98", "teal": "#117a8b"}
CYCLE = [COLORS[k] for k in ("blue", "red", "green", "orange", "purple", "teal")]


_DECIMAL = re.compile(r"(?<=\d)\.(?=\d)")
_orig_set_text = matplotlib.text.Text.set_text


def _set_text_comma(self, s):
    """Десяткова кома в усіх підписах рисунків (мітки осей, заголовки, легенди, анотації)."""
    if isinstance(s, str) and "$" not in s:
        s = _DECIMAL.sub(",", s)
    return _orig_set_text(self, s)


def apply() -> None:
    """Застосувати єдині параметри matplotlib."""
    matplotlib.text.Text.set_text = _set_text_comma
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
        "legend.fontsize": 8, "axes.grid": True, "grid.alpha": 0.3, "grid.linestyle": "--",
        "axes.prop_cycle": matplotlib.cycler(color=CYCLE), "figure.dpi": 100, "savefig.dpi": 200,
        "savefig.bbox": "tight", "axes.spines.top": False, "axes.spines.right": False,
        "mathtext.fontset": "dejavusans",
    })


def save(fig, path) -> None:
    fig.savefig(path, facecolor="white")
    plt.close(fig)
