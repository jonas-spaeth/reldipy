"""Sphinx configuration for the reldipy documentation."""

from importlib.metadata import version as _version

# -- Project information -----------------------------------------------------

project = "reldipy"
author = "Jonas Spaeth"
copyright = "2026, Jonas Spaeth"  # noqa: A001
release = _version("reldipy")
version = ".".join(release.split(".")[:2])

# -- General configuration ---------------------------------------------------

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.intersphinx",
    "sphinx.ext.viewcode",
    "sphinx_copybutton",
    "myst_nb",
]

templates_path = ["_templates"]
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]

source_suffix = {
    ".rst": "restructuredtext",
    ".md": "myst-nb",
    ".ipynb": "myst-nb",
}

# Notebooks are stored without outputs and executed at build time, so a demo
# that no longer runs against the current API fails the build.
nb_execution_mode = "cache"
nb_execution_timeout = 300

# -- Autodoc / autosummary ---------------------------------------------------

autosummary_generate = True
autodoc_default_options = {
    "members": True,
    "undoc-members": True,
    "show-inheritance": True,
    "member-order": "bysource",
}
autodoc_typehints = "description"
autodoc_typehints_description_target = "documented_params"

napoleon_google_docstring = False
napoleon_numpy_docstring = True
napoleon_use_rtype = False
napoleon_preprocess_types = True

# -- Intersphinx -------------------------------------------------------------

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable", None),
    "xarray": ("https://docs.xarray.dev/en/stable", None),
    "matplotlib": ("https://matplotlib.org/stable", None),
}

# -- HTML output -------------------------------------------------------------

html_theme = "furo"
html_static_path = ["_static"]
html_title = f"reldipy {version}"
html_logo = "_static/logo.svg"
html_favicon = "_static/favicon.png"
html_theme_options = {
    "source_repository": "https://github.com/jonas-spaeth/reldipy",
    "source_branch": "main",
    "source_directory": "docs/",
}
