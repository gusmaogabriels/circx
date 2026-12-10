"""Documentation-only build. Do not import JAX or execute numerical examples."""
project = 'circx'
author = 'Gabriel S. Gusmão'
copyright = '2026, circx contributors'
extensions = ['myst_parser', 'sphinx.ext.mathjax']
myst_enable_extensions = ['dollarmath', 'colon_fence']
myst_heading_anchors = 3
math_numfig = True
numfig = True
html_theme = 'sphinx_rtd_theme'
html_theme_options = {'navigation_depth': 3, 'collapse_navigation': False, 'logo_only': True}
html_static_path = ['_static']
templates_path = ['_templates']
html_css_files = ['scientific.css', 'navigation.css', 'decay-refinement.css']
html_js_files = ['navigation.js', 'decay-refinement.js']
html_title = 'circx solvers and applications'
html_logo = '_static/circx-logo.png'
html_show_sourcelink = True
html_context = {'display_github': False}
exclude_patterns = []
mathjax_path = 'https://cdn.jsdelivr.net/npm/mathjax@3.2.2/es5/tex-mml-chtml.js'
mathjax3_config = {
    'tex': {'tags': 'ams', 'useLabelIds': True},
}
rst_prolog = ''

from pathlib import Path
import re
release = re.search(r'__version__ = "([^"\n]+)"', (Path(__file__).resolve().parents[2] / "src/circx/_version.py").read_text()).group(1)
version = release
