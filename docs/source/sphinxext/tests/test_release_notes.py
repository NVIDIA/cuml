# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest

_EXTENSION = Path(__file__).parents[1] / "release_notes.py"
_SPEC = importlib.util.spec_from_file_location("release_notes", _EXTENSION)
assert _SPEC is not None and _SPEC.loader is not None
release_notes = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(release_notes)


def test_render_release_notes_normalizes_legacy_heading_levels():
    # rapids-pre-commit-hooks: disable-next-line[verify-hardcoded-version]
    changelog = """# cuML 26.08.00 (5 Aug 2026)

## New Features

- Added a feature.

# cuML 26.06.00 (3 Jun 2026)

### Fixed

#### Details
"""

    rendered = release_notes.render_release_notes(
        changelog, "../deprecation_policy/"
    )

    assert rendered.count("# Release notes\n") == 1
    # rapids-pre-commit-hooks: disable-next-line[verify-hardcoded-version]
    assert "## cuML 26.08.00 (5 Aug 2026)" in rendered
    assert "### New Features" in rendered
    assert "## cuML 26.06.00 (3 Jun 2026)" in rendered
    assert "### Fixed" in rendered
    assert "#### Details" in rendered


def test_render_release_notes_preserves_sectioned_hierarchy():
    changelog = """# Release notes

## Recent releases

Introductory prose.

# rapids-pre-commit-hooks: disable-next-line[verify-hardcoded-version]
### cuML 26.10.00 (unreleased)

#### Added

## Archive

Archive prose.

### cuml 25.08.00 (6 Aug 2025)

#### Fixed
"""

    rendered = release_notes.render_release_notes(changelog)

    assert rendered.count("# Release notes\n") == 1
    assert "## Recent releases\n" in rendered
    # rapids-pre-commit-hooks: disable-next-line[verify-hardcoded-version]
    assert "### cuML 26.10.00 (unreleased)\n" in rendered
    assert "#### Added\n" in rendered
    assert "## Archive\n" in rendered
    assert "### cuml 25.08.00 (6 Aug 2025)\n" in rendered
    assert "#### Fixed\n" in rendered


def test_render_release_notes_keeps_canonical_policy_link_version_local():
    rendered = release_notes.render_release_notes(
        "# Release notes\n\n"
        "[Policy](https://docs.nvidia.com/cuml/latest/deprecation_policy/)\n",
        "../deprecation_policy/",
    )
    assert "https://docs.nvidia.com/cuml/latest/" not in rendered
    assert "[Policy](../deprecation_policy/)" in rendered
    assert rendered.count("deprecation_policy") == 1


def test_render_release_notes_replaces_existing_title():
    changelog = """# Release notes

## Before the releases

## cuML unreleased

### Added
"""

    rendered = release_notes.render_release_notes(changelog)

    assert rendered.count("# Release notes\n") == 1
    assert "## Before the releases\n" in rendered
    assert rendered.count("## cuML unreleased\n") == 1
    assert "### Added\n" in rendered


class _Environment:
    def __init__(self):
        self.dependencies = []

    def note_dependency(self, dependency):
        self.dependencies.append(dependency)


class _Application:
    def __init__(self):
        self.env = _Environment()


def test_read_release_notes_registers_dependency(monkeypatch, tmp_path):
    changelog = tmp_path / "CHANGELOG.md"
    # rapids-pre-commit-hooks: disable-next-line[verify-hardcoded-version]
    changelog.write_text("# cuML 26.10.00 (unreleased)\n", encoding="utf-8")
    monkeypatch.setattr(release_notes, "_CHANGELOG", changelog)
    app = _Application()
    source = ["placeholder"]

    release_notes._read_release_notes(app, "release_notes", source)

    assert app.env.dependencies == [str(changelog)]
    assert source[0].startswith("# Release notes\n")


def test_read_release_notes_ignores_other_documents(monkeypatch, tmp_path):
    missing = tmp_path / "CHANGELOG.md"
    monkeypatch.setattr(release_notes, "_CHANGELOG", missing)
    app = _Application()
    source = ["unchanged"]

    release_notes._read_release_notes(app, "index", source)

    assert source == ["unchanged"]
    assert app.env.dependencies == []


def test_read_release_notes_reports_missing_changelog(monkeypatch, tmp_path):
    missing = tmp_path / "CHANGELOG.md"
    monkeypatch.setattr(release_notes, "_CHANGELOG", missing)
    app = _Application()

    with pytest.raises(RuntimeError, match=str(Path(missing))):
        release_notes._read_release_notes(app, "release_notes", [""])

    assert app.env.dependencies == [str(missing)]


@pytest.mark.parametrize("builder", ["html", "dirhtml"])
def test_sphinx_build_uses_checkout_changelog_and_tracks_updates(
    tmp_path, builder
):
    pytest.importorskip("sphinx")
    pytest.importorskip("recommonmark")
    source = tmp_path / "source"
    source.mkdir()
    changelog = tmp_path / "CHANGELOG.md"
    changelog.write_text(
        "# Release notes\n\n## Recent releases\n\n"
        "[Policy](https://docs.nvidia.com/cuml/latest/deprecation_policy/)\n\n"
        "### cuML unreleased\n\n#### Highlights\n\nCheckout-specific entry.\n",
        encoding="utf-8",
    )
    (source / "conf.py").write_text(
        "import sys\n"
        f"sys.path.insert(0, {str(_EXTENSION.parent)!r})\n"
        "import release_notes\n"
        "from pathlib import Path\n"
        f"release_notes._CHANGELOG = Path({str(changelog)!r})\n"
        "extensions = ['recommonmark', 'release_notes']\n"
        "source_suffix = {'.rst': 'restructuredtext', '.md': 'markdown'}\n",
        encoding="utf-8",
    )
    (source / "index.rst").write_text(
        "Test docs\n=========\n\n.. toctree::\n\n"
        "   release_notes\n   deprecation_policy\n   api/index\n",
        encoding="utf-8",
    )
    (source / "release_notes.md").write_text("Placeholder\n", encoding="utf-8")
    (source / "deprecation_policy.md").write_text(
        (_EXTENSION.parents[1] / "deprecation_policy.md").read_text(
            encoding="utf-8"
        ),
        encoding="utf-8",
    )
    (source / "api").mkdir()
    (source / "api/index.rst").write_text(
        "Python API\n==========\n", encoding="utf-8"
    )
    output = tmp_path / builder
    command = [
        sys.executable,
        "-m",
        "sphinx",
        "-W",
        "-b",
        builder,
        str(source),
        str(output),
    ]
    subprocess.run(command, check=True)
    page = output / (
        "release_notes.html"
        if builder == "html"
        else "release_notes/index.html"
    )
    html = page.read_text(encoding="utf-8")
    assert "Checkout-specific entry." in html
    policy_url = (
        "deprecation_policy.html"
        if builder == "html"
        else "../deprecation_policy/"
    )
    assert f'href="{policy_url}"' in html

    # Only the changelog changes: Sphinx must invalidate the placeholder page.
    changelog.write_text(
        changelog.read_text(encoding="utf-8").replace(
            "Checkout-specific entry.", "Updated checkout entry."
        ),
        encoding="utf-8",
    )
    modified = changelog.stat().st_mtime + 2
    os.utime(changelog, (modified, modified))
    subprocess.run(command, check=True)
    html = page.read_text(encoding="utf-8")
    assert "Updated checkout entry." in html
    assert "Checkout-specific entry." not in html
