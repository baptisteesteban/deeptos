"""Global page layout."""

from dash import html

from components import image_view, toolbar


def build_layout() -> html.Div:
    """Build the page layout: toolbar on top, image graph below.

    Returns
    -------
    dash.html.Div
        Root component.
    """
    return html.Div(
        [toolbar(), image_view()],
        style={"display": "flex", "flexDirection": "column", "height": "100vh"},
    )
