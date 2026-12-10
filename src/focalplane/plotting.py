"""Shared plotting helpers: saving figures, colormaps and the colour of each alignment.

Only the plot methods import this module, so computing never loads matplotlib. The house style is set by the caller
(`llplot.setup()`); the colours here come from llplot's palettes.
"""
from pathlib import Path

import llplot
from matplotlib.colors import LinearSegmentedColormap

SEQUENTIAL = LinearSegmentedColormap.from_list("focalplane_seq", llplot.SEQUENTIAL)
DIVERGING = LinearSegmentedColormap.from_list("focalplane_div", llplot.DIVERGING)
SURFACE_COLOUR = "#2171b5"
ALIGNMENT_COLOURS = {
    "tangent": "#2171b5",
    "best_height": "#D55E00",
    "own_sphere": "#009E73",
    "tangent_sphere": "#882255",
    "common_sphere": "#eda100",
}
CURVATURE_COLOURS = {"along": "#CC79A7", "around": "#56B4E9"}


def figure_path(figpath, suffix: str = ".pdf") -> Path:
    """The path to save a figure at: `figpath` with `suffix` added when it has none; its folder is created.

    Parameters
    ----------
    figpath : str or Path
        Where to save the figure.
    suffix : str, optional
        File type used when `figpath` has no suffix.

    Returns
    -------
    Path
    """
    path = Path(figpath)
    if not path.suffix:
        path = path.with_suffix(suffix)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def save(fig, figpath) -> Path | None:
    """Save `fig` at `figpath` (PDF when the path has no suffix) and leave it open; nothing when `figpath` is None.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
    figpath : str or Path or None

    Returns
    -------
    Path or None
        The file written.
    """
    if figpath is None:
        return None
    path = figure_path(figpath)
    fig.savefig(path)
    return path


def colours_for(alignments) -> list[str]:
    """One colour per entry of `alignments`: the alignment's own colour, or the next free llplot colour on a repeat.

    Parameters
    ----------
    alignments : sequence of str
        Alignment names, one per series.

    Returns
    -------
    list of str
    """
    used, out = set(), []
    spare = (c for c in llplot.CATEGORICAL if c not in ALIGNMENT_COLOURS.values())
    for name in alignments:
        colour = ALIGNMENT_COLOURS.get(name)
        if colour is None or colour in used:
            colour = next(spare)
        used.add(colour)
        out.append(colour)
    return out
