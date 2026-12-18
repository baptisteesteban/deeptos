"""Dash callbacks."""

from dash import Dash, Input, Output, no_update

from components import (
    IMAGE_GRAPH_ID,
    MESSAGE_ID,
    UPLOAD_ID,
    make_figure,
    make_graph_style,
)
from image_io import decode_upload


def register_callbacks(app: Dash) -> None:
    """Register all callbacks on the app.

    Parameters
    ----------
    app : dash.Dash
        Application to attach the callbacks to.
    """

    @app.callback(
        Output(IMAGE_GRAPH_ID, "figure"),
        Output(IMAGE_GRAPH_ID, "style"),
        Output(MESSAGE_ID, "children"),
        Input(UPLOAD_ID, "contents"),
        prevent_initial_call=True,
    )
    def load_image(contents: str | None):
        """Display the uploaded image, or an error message if it is invalid."""
        if contents is None:
            return no_update, no_update, no_update
        try:
            img = decode_upload(contents)
        except ValueError as e:
            return no_update, no_update, str(e)
        return make_figure(img), make_graph_style(img), ""
