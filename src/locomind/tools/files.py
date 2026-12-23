"""Sandboxed file tools restricted to the workspace/ directory."""

from __future__ import annotations

import re
from pathlib import Path

from langchain_core.tools import tool

from locomind.config import load_settings


def resolve_safe_path(raw_path: str, base_dir: Path) -> Path:
    """Resolve a relative path inside base_dir, rejecting escapes and symlinks.

    Raises:
        ValueError: If the path is empty, absolute, or resolves outside base_dir.
    """
    cleaned = raw_path.strip()
    if not cleaned:
        raise ValueError("Path cannot be empty.")

    candidate = Path(cleaned)
    if candidate.is_absolute():
        raise ValueError("Absolute paths are not allowed; use a path inside workspace/.")

    base_resolved = base_dir.resolve()
    target_resolved = (base_resolved / candidate).resolve()

    if target_resolved == base_resolved:
        raise ValueError("Path must point to a file inside workspace/, not the folder itself.")
    if not target_resolved.is_relative_to(base_resolved):
        raise ValueError(f"Access denied: '{raw_path}' escapes workspace/.")

    return target_resolved


def read_workspace_file(raw_path: str, base_dir: Path) -> str:
    """Read a UTF-8 text file from inside base_dir."""
    try:
        target = resolve_safe_path(raw_path, base_dir)
        if not target.exists():
            return f"Error: file '{raw_path}' does not exist."
        if not target.is_file():
            return f"Error: '{raw_path}' is not a file."
        return target.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        return f"Error: {exc}"


def write_workspace_file(raw_path: str, text: str, base_dir: Path) -> str:
    """Write a UTF-8 text file inside base_dir."""
    try:
        base_dir.mkdir(parents=True, exist_ok=True)
        target = resolve_safe_path(raw_path, base_dir)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
        rel = target.relative_to(base_dir.resolve())
        return f"Wrote {len(text)} characters to workspace/{rel}."
    except (OSError, ValueError) as exc:
        return f"Error: {exc}"


def save_workspace_note(title: str, text: str, base_dir: Path) -> str:
    """Save a markdown note under workspace/notes/."""
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "-", title.strip().lower()).strip("-")
    if not slug:
        return "Error: note title must contain at least one letter or digit."
    rel_path = f"notes/{slug}.md"
    content = f"# {title.strip()}\n\n{text.strip()}\n"
    return write_workspace_file(rel_path, content, base_dir)


@tool
def read_file(path: str) -> str:
    """Read a text file from inside the workspace/ folder.

    Args:
        path: Relative path inside workspace/ (e.g. "notes/todo.md").
    """
    settings = load_settings()
    return read_workspace_file(path, settings.workspace_dir)


@tool
def write_file(path: str, text: str) -> str:
    """Write text to a file inside the workspace/ folder.

    Args:
        path: Relative path inside workspace/ (e.g. "draft.txt").
        text: Text content to write.
    """
    settings = load_settings()
    return write_workspace_file(path, text, settings.workspace_dir)


@tool
def save_note(title: str, text: str) -> str:
    """Save a titled note as a markdown file in workspace/notes/.

    Args:
        title: Short title for the note.
        text: Body content of the note.
    """
    settings = load_settings()
    return save_workspace_note(title, text, settings.workspace_dir)
