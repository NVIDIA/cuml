# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory


def check_incremental_build(tmp_path: Path) -> None:
    source = tmp_path / "docs" / "source"
    extensions = source / "sphinxext"
    extensions.mkdir(parents=True)
    shutil.copy(Path(__file__).parents[1] / "release_notes.py", extensions)
    (source / "conf.py").write_text(
        "import sys\n"
        f"sys.path.insert(0, {str(extensions)!r})\n"
        "extensions = ['recommonmark', 'release_notes']\n"
        "source_suffix = {'.rst': 'restructuredtext', '.md': 'markdown'}\n"
    )
    (source / "index.rst").write_text(
        "Docs\n====\n\n.. toctree::\n\n   release_notes\n   deprecation_policy\n"
    )
    (source / "release_notes.md").touch()
    (source / "deprecation_policy.md").write_text("# Deprecation policy\n")

    changelog = tmp_path / "CHANGELOG.md"
    policy_url = "https://docs.nvidia.com/cuml/latest/deprecation_policy/"
    changelog.write_text(
        f"# Release notes\n\nFirst release entry. [Policy]({policy_url})\n"
    )
    output = tmp_path / "html"
    build = [
        sys.executable,
        "-m",
        "sphinx",
        "-W",
        "-b",
        "dirhtml",
        source,
        output,
    ]
    subprocess.run(build, check=True)
    page = output / "release_notes" / "index.html"
    html = page.read_text(encoding="utf-8")
    assert "First release entry." in html
    assert 'href="../deprecation_policy/"' in html
    assert policy_url not in html

    changelog.write_text("# Release notes\n\nNew release entry.\n")
    # Ensure Sphinx sees a newer file even on coarse-resolution filesystems.
    modified = page.stat().st_mtime + 2
    os.utime(changelog, (modified, modified))
    subprocess.run(build, check=True)
    assert "New release entry." in page.read_text(encoding="utf-8")


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        check_incremental_build(Path(tmp))
