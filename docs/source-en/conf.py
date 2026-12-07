# Copyright 2026 The RUAInfer Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

project = "RUAInfer"
author = "RUAInfer Contributors"
copyright = "2026, RUAInfer Contributors"
version = "0.1.0"
release = "0.1.0"
language = "en"
html_search_language = "en"

extensions = [
    "sphinx_copybutton",
    "sphinx_design",
]

source_suffix = {".rst": "restructuredtext"}
root_doc = "index"
templates_path = ["../_templates"]
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]

html_theme = "pydata_sphinx_theme"
html_title = "RUAInfer Documentation"
html_show_sourcelink = False
html_static_path = ["../_static"]
html_css_files = ["css/custom.css"]
html_js_files = [
    "js/lang-switcher.js",
    "js/sidebar-nav.js",
    "js/theme-toggle.js",
]
html_sidebars = {
    "**": [
        "sidebar-brand",
        "search-field",
        "sidebar-tools",
        "global-sidebar-nav",
    ]
}

html_theme_options = {
    "search_bar_text": "Search docs…",
    "navbar_start": [],
    "navbar_center": [],
    "navbar_end": [],
    "navbar_align": "left",
    "secondary_sidebar_items": {"**": ["page-toc"], "index": []},
    "collapse_navigation": False,
    "show_nav_level": 1,
    "navigation_depth": 4,
    "icon_links": [
        {
            "name": "GitHub",
            "url": "https://github.com/RLinf/RUAInfer",
            "icon": "fab fa-github",
            "type": "fontawesome",
        }
    ],
}
