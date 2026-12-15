"""Independent DexRL documentation; no learning runtime is imported."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from urllib.parse import urljoin, urlsplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/docs"))

from build_site import repository_provider, repository_url, site_urls  # noqa: E402

project = "DexRL"
author = "The Dex Team"
copyright = "2026, NVIDIA Corporation"
language = "en"
root_doc = "index"
source_suffix = {".md": "markdown"}
extensions = ["myst_parser", "sphinx_copybutton", "sphinx_design"]
exclude_patterns = []
nitpicky = True
myst_enable_extensions = ["colon_fence", "deflist", "substitution", "dollarmath"]
myst_heading_anchors = 6

html_theme = "sphinx_book_theme"
html_title = "DexRL Documentation"
html_baseurl = os.environ.get("DOCS_SITE_URL", "")
if html_baseurl:
    site_url = urlsplit(html_baseurl)
    if (
        site_url.scheme not in {"http", "https"}
        or not site_url.netloc
        or site_url.query
        or site_url.fragment
    ):
        raise ValueError(
            "DOCS_SITE_URL must be an absolute HTTP(S) base URL without query or fragment"
        )
    html_baseurl = html_baseurl.rstrip("/") + "/"
    share_image = ""
    if site_url.hostname not in {"localhost", "127.0.0.1", "0.0.0.0", "::1"}:
        share_image = urljoin(html_baseurl, "_static/media/rizon-physx-v4.webp")
else:
    share_image = ""
html_logo = "assets/brand/dexrl-mark.svg"
html_favicon = "assets/brand/dexrl-mark.svg"
html_static_path = ["assets"]
html_css_files = ["stylesheets/theme.css"]
html_js_files = ["scripts/docs.js"]
templates_path = ["_templates"]
html_show_sourcelink = False
html_copy_source = False
html_show_sphinx = False
html_domain_indices = False
html_use_index = False
html_context = {
    "default_mode": "light",
    "dex_sites": site_urls(),
    "dex_description": "The robot learning library. Train with Isaac Lab, compose policy models and replay rules, evaluate checkpoints, and extend your learning algorithms.",
    "dex_share_image": share_image,
    "dex_share_image_alt": "Rizon–Sharpa lift in simulation.",
}


html_theme_options = {
    "repository_url": repository_url(),
    "repository_provider": repository_provider(),
    "use_repository_button": True,
    "use_download_button": False,
    "use_fullscreen_button": True,
    "show_toc_level": 2,
    "show_navbar_depth": 1,
    "collapse_navigation": True,
    "secondary_sidebar_items": {"**": ["page-toc"], "index": []},
}
html_sidebars = {
    "**": [
        "navbar-logo.html",
        "search-button-field.html",
        "manual-nav.html",
        "related-documentation.html",
    ]
}
copybutton_prompt_text = r"\$ "
copybutton_prompt_is_regexp = True
