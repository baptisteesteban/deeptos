"""Sphinx configuration for the deeptos documentation."""

import ast
from pathlib import Path

import matplotlib
from sphinx.application import Sphinx
from sphinx.errors import ExtensionError

matplotlib.use("Agg")

project = "deeptos"
extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx_gallery.gen_gallery",
]
templates_path = ["_templates"]
myst_enable_extensions = ["dollarmath"]
exclude_patterns = ["_build", "concepts/GALLERY_HEADER.rst"]
autosummary_generate = True
nitpick_ignore = [
    ("py:class", "numpy.ndarray"),
    ("py:class", "numpy.floating"),
    ("py:class", "numpy.integer"),
    ("py:class", "optional"),
]

sphinx_gallery_conf = {
    "examples_dirs": "concepts",
    "gallery_dirs": "auto_concepts",
    "filename_pattern": r"\.py$",
    "abort_on_example_error": True,
    "write_computation_times": False,
}


def parse_concept_markdown(app: Sphinx, docname: str, source: list[str]) -> None:
    """Render a concept gallery docstring as Markdown.

    Parameters
    ----------
    app : sphinx.application.Sphinx
        Sphinx application.
    docname : str
        Name of the document being read.
    source : list[str]
        Mutable list containing the document source.
    """
    if not docname.startswith("auto_concepts/"):
        return

    relative = Path(docname).relative_to("auto_concepts").with_suffix(".py")
    concept = Path(app.srcdir) / "concepts" / relative
    if not concept.is_file():
        return

    text = concept.read_text(encoding="utf-8")
    docstring = ast.get_docstring(ast.parse(text))
    if docstring is None or source[0].count(docstring) != 1:
        raise ExtensionError(f"Could not locate the Markdown docstring in {docname}")
    if not text.startswith('r"""'):
        raise ExtensionError(f'The concept docstring must start with r""": {concept}')
    include = (
        f".. include:: /concepts/{relative.as_posix()}\n"
        "   :parser: myst_parser.sphinx_\n"
        '   :start-after: r"""\n'
        '   :end-before: """\n'
    )
    source[0] = source[0].replace(docstring, include, 1)


def setup(app: Sphinx) -> dict[str, bool]:
    """Register the Markdown bridge for the generated gallery page.

    Parameters
    ----------
    app : sphinx.application.Sphinx
        Sphinx application.

    Returns
    -------
    dict[str, bool]
        Sphinx extension parallel-safety metadata.
    """
    app.connect("source-read", parse_concept_markdown)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
