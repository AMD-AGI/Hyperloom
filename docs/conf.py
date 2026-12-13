# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The Sphinx build of Hyperloom 2.0's documentation.

The frame is Hyperloom 1.x's: the ROCm documentation's theme, pages in MyST Markdown, and one table of contents,
``sphinx/_toc.yml.in``. A page that is not in the table of contents is not part of the site, and
``tests/test_docs.py`` fails for one.

Build it from the tree's root, in an environment that has ``docs/sphinx/requirements.txt``, with 1.x's line:

    python3 -m sphinx -b html docs docs/_build/html

The theme asks git which repository the pages come from, so the tree must be a clone, and it fetches the ROCm
sites' own lists from the network as it starts. It warns of what those lists lack, which is why warnings do not
stop the build; a warning that names a page of ours is ours to mend.
"""

import os
import re

_repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def _package_version() -> str:
    """The version the package states, read from its source: the build needs no install of Hyperloom."""
    with open(os.path.join(_repo_root, "hyperloom", "__init__.py"), encoding="utf-8") as source:
        stated = re.search(r'^__version__\s*=\s*"([^"]+)"', source.read(), re.M)
    if stated is None:
        raise RuntimeError("hyperloom/__init__.py states no __version__")
    return stated.group(1)


version_number = _package_version()

html_theme = "rocm_docs_theme"
html_theme_options = {
    "flavor": "hyperloom",
    "header_title": f"Hyperloom {version_number}",
    "header_link": "https://rocm.docs.amd.com/projects/hyperloom/en/latest/",
    "version_list_link": False,
    "use_repository_button": True,
    "use_issues_button": True,
    "nav_secondary_items": {
        "GitHub": "https://github.com/AMD-AGI/Hyperloom",
        "Community": False,
        "Blogs": "https://rocm.blogs.amd.com/",
        "ROCm Developer Hub": "https://www.amd.com/en/developer/resources/rocm-hub.html",
        "Infinity Hub": "https://www.amd.com/en/developer/resources/infinity-hub.html",
        "Support": "https://github.com/AMD-AGI/Hyperloom/issues/new/choose",
    },
    "link_main_doc": False,
}

# ``use_repository_button`` makes sphinx-book-theme call get_repo_parts(context), which walks ["github", "bitbucket",
# "gitlab"] looking for a ``<provider>_url`` key and returns None, not a tuple, when it finds none.
_SOURCE_REPO_CONTEXT = {
    "github_url": "https://github.com",
    "github_user": "AMD-AGI",
    "github_repo": "Hyperloom",
    "github_version": "hyperloom-2.0",
    "doc_path": "docs",
}


def setup(app):
    """Supply the repository keys sphinx-book-theme unpacks without checking."""

    def _add_source_repo_context(_app, _pagename, _templatename, context, _doctree):
        for key, value in _SOURCE_REPO_CONTEXT.items():
            context.setdefault(key, value)

    # Ahead of sphinx-book-theme's own html-page-context handlers (default 500).
    app.connect("html-page-context", _add_source_repo_context, priority=100)


# Article info display
setting_all_article_info = True
all_article_info_os = ["linux"]
all_article_info_author = ""

project = "Hyperloom"
author = "Advanced Micro Devices, Inc."
# Sphinx reads this name as it reads ``copyright``, which would shadow a builtin here.
project_copyright = "2026 Advanced Micro Devices, Inc."
version = version_number
release = version_number

# The table of contents: the theme writes sphinx/_toc.yml from sphinx/_toc.yml.in at each build.
external_toc_path = "./sphinx/_toc.yml"

exclude_patterns = [
    "_build",
    "_templates",
]

extensions = [
    "rocm_docs",
    "sphinxcontrib.mermaid",
]

html_title = f"{project} {version_number} documentation"

external_projects_current_project = "Hyperloom"

# Render Mermaid fences as directives while preserving GitHub-compatible Markdown.
myst_fence_as_directive = ["mermaid"]
mermaid_height = "auto"
