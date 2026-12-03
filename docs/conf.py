import os
import sys

sys.path.insert(0, os.path.abspath(".."))
import tcc_ironl  # noqa: E402

project = "TCC-IRoNL"
author = "Linus Nwankwo, Elmar Rueckert"
copyright = "2024-2026, Chair of Cyber-Physical Systems, Montanuniversität Leoben"
release = tcc_ironl.__version__

extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx_copybutton",
]
source_suffix = {".md": "markdown", ".rst": "restructuredtext"}
exclude_patterns = ["_build"]
myst_heading_anchors = 3
myst_enable_extensions = ["colon_fence", "deflist", "attrs_inline", "html_image"]
autodoc_member_order = "bysource"
autodoc_typehints = "description"

autodoc_mock_imports = ["openai", "sentence_transformers"]
copybutton_prompt_text = r"\$ "
copybutton_prompt_is_regexp = True

html_theme = "sphinx_rtd_theme"
html_title = "TCC-IRoNL Documentation"
html_static_path = ["_static"]
html_css_files = ["custom.css"]
html_show_sphinx = False  
html_theme_options = {"navigation_depth": 3, "collapse_navigation": False}
html_context = {
    "display_github": True,
    "github_user": "LinusNEP",
    "github_repo": "TCC-IRoNL",
    "github_version": "main",
    "conf_py_path": "/docs/",
}
