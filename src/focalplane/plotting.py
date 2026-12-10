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
SPARE_COLOURS = ("#56B4E9", "#e87ba4")  # for a repeated alignment; distinct from the 5 above (dataviz validator, all pairs)
MARKERS = ("o", "s", "D", "^", "v", "P", "X")  # one per series, so that colour is not the only difference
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
    """One colour per entry of `alignments`: the alignment's own colour, or the next spare colour on a repeat.

    Parameters
    ----------
    alignments : sequence of str
        Alignment names, one per series.

    Returns
    -------
    list of str

    Raises
    ------
    ValueError
        When more series repeat an alignment than there are spare colours.
    """
    used, out = set(), []
    spare = iter(SPARE_COLOURS)
    for name in alignments:
        colour = ALIGNMENT_COLOURS.get(name)
        if colour is None or colour in used:
            colour = next(spare, None)
            if colour is None:
                raise ValueError(f"only {len(SPARE_COLOURS)} series can repeat an alignment (no distinct colour left): "
                                 f"plot fewer focal planes")
        used.add(colour)
        out.append(colour)
    return out
