"""Tests for sandboxed workspace file tools and path-traversal security."""

from __future__ import annotations

from pathlib import Path

import pytest

from locomind.tools.files import (
    read_workspace_file,
    resolve_safe_path,
    save_workspace_note,
    write_workspace_file,
)


def test_write_and_read_inside_workspace(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    msg = write_workspace_file("hello.txt", "LocoMind test", workspace)
    assert "workspace/hello.txt" in msg
    assert read_workspace_file("hello.txt", workspace) == "LocoMind test"


def test_save_note_creates_slug_under_notes(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    msg = save_workspace_note("My Study Plan!", "Step 1: Learn LangGraph", workspace)
    assert "workspace/notes/my-study-plan.md" in msg
    content = read_workspace_file("notes/my-study-plan.md", workspace)
    assert content.startswith("# My Study Plan!")
    assert "Step 1: Learn LangGraph" in content


@pytest.mark.parametrize(
    "bad_path",
    [
        "",
        ".",
        "../secret.txt",
        "notes/../../secret.txt",
        "/etc/passwd",
    ],
)
def test_rejects_traversal_and_absolute_paths(tmp_path: Path, bad_path: str) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    with pytest.raises(ValueError):
        resolve_safe_path(bad_path, workspace)


def test_rejects_symlink_escaping_workspace(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("secret", encoding="utf-8")

    escape_link = workspace / "leak.txt"
    escape_link.symlink_to(outside)

    result = read_workspace_file("leak.txt", workspace)
    assert result.startswith("Error: Access denied:")
