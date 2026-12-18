"""Application factory of the tosviz2d app."""

from dash import Dash

from callbacks import register_callbacks
from layout import build_layout


def create_app() -> Dash:
    """Create the Dash application.

    Returns
    -------
    dash.Dash
        Configured application.
    """
    app = Dash(__name__)
    app.layout = build_layout()
    register_callbacks(app)
    return app
