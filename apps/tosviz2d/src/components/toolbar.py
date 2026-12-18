"""Top bar. Add new tools by appending components to ``TOOLS``."""

from dash import dcc, html
from dash.development.base_component import Component

UPLOAD_ID = "load-image"
MESSAGE_ID = "message"
DEPTH_STEP_ID = "depth-step"
MAX_DEPTH_STEP = 30


def _load_image_tool() -> Component:
    """Create the "Load image" upload button.

    Returns
    -------
    dash.development.base_component.Component
        Upload component.
    """
    return dcc.Upload(
        id=UPLOAD_ID,
        children=html.Button("Load image"),
        multiple=False,
    )


def _depth_step_tool() -> Component:
    """Create the slider setting the depth step between displayed level lines.

    Returns
    -------
    dash.development.base_component.Component
        Labelled slider.
    """
    return html.Div(
        [
            html.Label("Depth step"),
            html.Div(
                dcc.Slider(
                    id=DEPTH_STEP_ID,
                    min=1,
                    max=MAX_DEPTH_STEP,
                    step=1,
                    value=1,
                    marks={1: "1", 10: "10", 20: "20", 30: "30"},
                    tooltip={"placement": "bottom", "always_visible": False},
                    updatemode="mouseup",
                ),
                style={"width": "300px"},
            ),
        ],
        style={"display": "flex", "alignItems": "center", "gap": "0.5rem"},
    )


def toolbar() -> html.Div:
    """Create the top bar holding all tools and a message area.

    Returns
    -------
    dash.html.Div
        Toolbar component.
    """
    tools = [_load_image_tool(), _depth_step_tool()]
    return html.Div(
        [*tools, html.Span(id=MESSAGE_ID, style={"color": "crimson"})],
        style={
            "display": "flex",
            "alignItems": "center",
            "gap": "1rem",
            "padding": "0.5rem 1rem",
            "background": "#eee",
            "borderBottom": "1px solid #ccc",
        },
    )
