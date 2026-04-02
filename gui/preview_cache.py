from __future__ import annotations

from pathlib import Path


class PreviewCache:
    def __init__(self) -> None:
        self._index: dict[str, Path] = {}
        self._indexed_root: Path | None = None
        self._last_mode: str | None = None
        self._last_path: Path | None = None

    def rebuild(self, root: Path) -> None:
        # Deterministic policy: the first discovered path for a basename wins.
        # Sorting by relative path keeps traversal stable across platforms.
        self._index.clear()
        self._indexed_root = root.resolve(strict=False)
        if not root.is_dir():
            return
        for path in sorted(root.rglob("*"), key=lambda p: p.relative_to(root).as_posix()):
            if path.is_file():
                self._index.setdefault(path.name, path)

    def resolve(self, basename: str) -> Path | None:
        return self._index.get(basename)

    def is_built_for(self, root: Path) -> bool:
        return self._indexed_root == root.resolve(strict=False)

    def remember_last_preview(self, mode: str, path: Path) -> None:
        self._last_mode = mode
        self._last_path = path

    def is_same_preview(self, mode: str, path: Path) -> bool:
        return self._last_mode == mode and self._last_path == path
