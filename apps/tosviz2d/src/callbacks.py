"""Dash callbacks."""

import numpy as np
from dash import Dash, Input, Output, ctx, no_update

from components import (
    DEPTH_STEP_ID,
    IMAGE_GRAPH_ID,
    MESSAGE_ID,
    UPLOAD_ID,
    make_figure,
    make_graph_style,
)
from image_io import decode_upload
from level_lines import LevelLines, level_lines

# Last computed result, kept server-side as it is too large to send to the
# browser; the app serves a single user.
_current: tuple[np.ndarray, LevelLines] | None = None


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
        Input(DEPTH_STEP_ID, "value"),
        prevent_initial_call=True,
    )
    def update(contents: str | None, depth_step: int):
        """Load an image or change the depth step, and redraw the figure."""
        global _current
        if ctx.triggered_id == UPLOAD_ID:
            if contents is None:
                return no_update, no_update, no_update
            try:
                img = decode_upload(contents)
            except ValueError as e:
                return no_update, no_update, str(e)
            _current = level_lines(img)
            return (
                make_figure(*_current, depth_step),
                make_graph_style(_current[0]),
                "",
            )
        if _current is None:
            return no_update, no_update, no_update
        return make_figure(*_current, depth_step), no_update, no_update
