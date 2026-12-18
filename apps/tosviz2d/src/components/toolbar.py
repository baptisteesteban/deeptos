"""Top bar. Add new tools by appending components to ``TOOLS``."""

from dash import dcc, html
from dash.development.base_component import Component

UPLOAD_ID = "load-image"
MESSAGE_ID = "message"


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


def toolbar() -> html.Div:
    """Create the top bar holding all tools and a message area.

    Returns
    -------
    dash.html.Div
        Toolbar component.
    """
    tools = [_load_image_tool()]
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
