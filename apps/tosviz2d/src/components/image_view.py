"""Graph displaying the image."""

import numpy as np
import plotly.graph_objects as go
from dash import dcc, html
from plotly.colors import sample_colorscale

from level_lines import LevelLines

IMAGE_GRAPH_ID = "image-graph"
LINE_COLORSCALE = "Turbo"


def make_figure(
    F: np.ndarray | None = None,
    lines: LevelLines | None = None,
    depth_step: int = 1,
) -> go.Figure:
    """Build the figure displaying the level-line map and the level lines.

    Parameters
    ----------
    F : numpy.ndarray, optional
        Two-dimensional ``uint8`` level-line map on the immersed grid. An
        empty figure is built if None.
    lines : dict[int, tuple[numpy.ndarray, numpy.ndarray]], optional
        Level lines by inclusion depth, in image domain coordinates.
    depth_step : int, optional
        Only the lines of depths 1, 1 + depth_step, 1 + 2 * depth_step, ...
        are displayed.

    Returns
    -------
    plotly.graph_objects.Figure
        Figure with a fixed 0-255 grayscale range, equal aspect ratio, and
        level lines colored by inclusion depth.
    """
    fig = go.Figure()
    if F is not None:
        fig.add_trace(
            go.Heatmap(
                z=F,
                x=np.arange(F.shape[1]) / 2,
                y=np.arange(F.shape[0]) / 2,
                colorscale="gray",
                zmin=0,
                zmax=255,
                showscale=False,
                hovertemplate="x=%{x}, y=%{y}, value=%{z}<extra></extra>",
            )
        )
    lines = lines or {}
    max_depth = max(lines, default=1)
    for depth, (x, y) in sorted(lines.items()):
        if (depth - 1) % depth_step:
            continue
        color = sample_colorscale(LINE_COLORSCALE, depth / max(max_depth, 1))[0]
        fig.add_trace(
            go.Scattergl(
                x=x,
                y=y,
                mode="lines",
                line={"color": color, "width": 1.5},
                hoverinfo="skip",
                showlegend=False,
            )
        )
    fig.update_layout(margin={"l": 0, "r": 0, "t": 0, "b": 0})
    fig.update_xaxes(visible=False, constrain="domain")
    fig.update_yaxes(visible=False, scaleanchor="x", autorange="reversed")
    return fig


def make_graph_style(F: np.ndarray | None = None) -> dict[str, str]:
    """Compute the graph style so that it exactly fits the image.

    The graph takes the image aspect ratio and is as large as possible while
    staying inside its (padded) container.

    Parameters
    ----------
    F : numpy.ndarray, optional
        Displayed two-dimensional array. The graph is hidden if None.

    Returns
    -------
    dict[str, str]
        CSS style of the graph.
    """
    if F is None:
        return {"display": "none"}
    h, w = F.shape
    return {
        "aspectRatio": f"{w} / {h}",
        "width": f"min(100cqw, 100cqh * {w} / {h})",
    }


def image_view() -> html.Div:
    """Create the container holding the centered image graph.

    Returns
    -------
    dash.html.Div
        Padded container with an initially hidden graph, filled by callbacks.
    """
    return html.Div(
        dcc.Graph(
            id=IMAGE_GRAPH_ID,
            figure=make_figure(),
            style=make_graph_style(),
            config={"scrollZoom": True},
            responsive=True,
        ),
        style={
            "flex": "1",
            "minHeight": "0",
            "padding": "16px",
            "boxSizing": "border-box",
            "containerType": "size",
            "display": "flex",
            "justifyContent": "center",
            "alignItems": "center",
        },
    )
