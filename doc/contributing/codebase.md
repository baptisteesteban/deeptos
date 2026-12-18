# Contributing to the code base

## Package structure

The `deeptos` package is the main module. It is organized into submodules, and
each package or submodule has an `__init__.py` that defines its public API by
exposing the functionality intended for callers.

Implementation modules are private: prefix their filenames with `_` and do
not make callers import or depend on those modules directly. Each implementation
module should focus on one functionality. For example:

```text
deeptos/
├── __init__.py
├── topo/
    ├── __init__.py
    └── _immersion.py
└── utils/
    ├── __init__.py
    └── _add_median_border.py
```

Callers should use the public package API, such as
`from deeptos.topo import immersion` or
`from deeptos.utils import add_median_border`, rather than importing from
private implementation modules such as `deeptos.topo._immersion`.

## Naming and responsibilities

- Give each private implementation file one clear functionality and a
  descriptive `_`-prefixed name.
- Keep auxiliary functions that are used only once local to their
  implementation and prefix their names with `_` to mark them as private.
- When an auxiliary function is used in two or more places in the codebase,
  promote it to a public function: remove the leading underscore from its name
  and expose it through the appropriate `__init__.py`. It may have its own
  private implementation file if that helps keep responsibilities clear.
- Expose supported functionality through the nearest `__init__.py`. Keep
  implementation details and private helpers out of the public API.

## Function docstrings

Every function, including private helpers, must have a docstring written in the
NumPy format. Include the relevant sections, such as `Parameters`, `Returns`,
and `Raises`.

```python
def immersion(img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Create the interval-valued immersion of a grayscale image.

    Parameters
    ----------
    img : numpy.ndarray
        Two-dimensional input image.

    Returns
    -------
    tuple[numpy.ndarray, numpy.ndarray]
        The minimum and maximum interval value arrays.
    """
```

## API reference

When adding a public function to `deeptos` or one of its submodules, expose it
through the appropriate `__init__.py` and include it in that module's
`__all__`. Its docstring will then be available to generate the corresponding
API reference page; do not edit generated API pages manually.

## Code quality checks

Before submitting changes, ensure the codebase passes all of these checks:

```sh
uv run ruff format --check .
uv run ruff check .
uv run ty check
```

## Tests

Every public function must have tests written with `pytest`. Put tests in the
top-level `tests/` directory, mirroring the package's submodule structure and
using `test_`-prefixed files for the functionality under test. For example:

```text
deeptos/topo/
└── _immersion.py
tests/
└── topo/
    └── test_immersion.py
```

Run the test suite with:

```sh
uv run pytest
```