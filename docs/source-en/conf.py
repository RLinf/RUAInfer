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

extensions = [
    "sphinx_copybutton",
]

templates_path = []
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]

html_theme = "furo"
html_title = "RUAInfer Documentation"
html_logo = "../../assets/ruainfer_logo.png"
html_static_path = ["../_static"]
html_css_files = ["css/custom.css"]
html_theme_options = {
    "source_repository": "https://github.com/RLinf/RUAInfer/",
    "source_branch": "main",
    "source_directory": "docs/source-en/",
}
