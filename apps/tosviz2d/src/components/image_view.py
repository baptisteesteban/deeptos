"""Graph displaying the image."""

import numpy as np
import plotly.graph_objects as go
from dash import dcc, html

IMAGE_GRAPH_ID = "image-graph"


def make_figure(img: np.ndarray | None = None) -> go.Figure:
    """Build the figure displaying a grayscale image.

    Parameters
    ----------
    img : numpy.ndarray, optional
        Two-dimensional ``uint8`` image. An empty figure is built if None.

    Returns
    -------
    plotly.graph_objects.Figure
        Figure with a fixed 0-255 grayscale range and equal aspect ratio.
    """
    fig = go.Figure()
    if img is not None:
        fig.add_trace(
            go.Heatmap(
                z=img,
                colorscale="gray",
                zmin=0,
                zmax=255,
                showscale=False,
                hovertemplate="x=%{x}, y=%{y}, value=%{z}<extra></extra>",
            )
        )
    fig.update_layout(margin={"l": 0, "r": 0, "t": 0, "b": 0})
    fig.update_xaxes(visible=False, constrain="domain")
    fig.update_yaxes(visible=False, scaleanchor="x", autorange="reversed")
    return fig


def make_graph_style(img: np.ndarray | None = None) -> dict[str, str]:
    """Compute the graph style so that it exactly fits the image.

    The graph takes the image aspect ratio and is as large as possible while
    staying inside its (padded) container.

    Parameters
    ----------
    img : numpy.ndarray, optional
        Two-dimensional image. The graph is hidden if None.

    Returns
    -------
    dict[str, str]
        CSS style of the graph.
    """
    if img is None:
        return {"display": "none"}
    h, w = img.shape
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
