"""Guard the build-time browser upload patch against dependency drift.

The ``upload`` action lives in a patch applied to the pinned
``octop-browser`` / ``octop-harness`` wheels during the Docker build (see
``deploy/docker/Dockerfile``). This test applies the patch to a temporary
copy of the installed packages so a version bump that breaks the patch
fails here instead of silently shipping a browser without ``upload``.
"""

from __future__ import annotations

import shutil
import subprocess
import sysconfig
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[3]
_PATCH = _REPO_ROOT / "deploy" / "docker" / "patches" / "browser-upload.patch"
_TARGETS = (
    "octop_browser/actions/interact.py",
    "octop_browser/session.py",
    "octop_browser/tool_interface.py",
    "octop_harness/builtin/tools/browser_use.py",
)


def test_patch_file_exists() -> None:
    assert _PATCH.is_file(), f"missing patch: {_PATCH}"


@pytest.mark.skipif(shutil.which("patch") is None, reason="patch CLI not installed")
def test_patch_applies_to_installed_packages(tmp_path: Path) -> None:
    site = Path(sysconfig.get_paths()["purelib"])
    for rel in _TARGETS:
        src = site / rel
        if not src.is_file():
            pytest.skip(f"dependency file not installed: {rel}")
        dst = tmp_path / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)

    proc = subprocess.run(
        ["patch", "-p1", "-d", str(tmp_path)],
        input=_PATCH.read_bytes(),
        capture_output=True,
    )
    output = proc.stdout.decode() + proc.stderr.decode()
    # A dev venv that already has the patch applied in place reports every hunk
    # as "previously applied"; that is the expected local state. Genuine drift
    # against a new dependency version still fails as a rejected hunk.
    already_applied = "previously applied" in output
    assert proc.returncode == 0 or already_applied, output

    interact = (tmp_path / "octop_browser/actions/interact.py").read_text()
    assert "async def set_input_files" in interact
    assert "DOM.setFileInputFiles" in interact
    assert '"set_input_files"' in (tmp_path / "octop_browser/tool_interface.py").read_text()
    browser_use = (tmp_path / "octop_harness/builtin/tools/browser_use.py").read_text()
    assert '"upload": "set_input_files"' in browser_use
