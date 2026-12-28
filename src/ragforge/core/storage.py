"""Safe local blob storage for uploaded documents.

Storage keys are always server-generated; client filenames are never used as
paths. Reads validate key format and resolved-path containment.
"""

from __future__ import annotations

import os
import re
import uuid
from pathlib import Path

from ragforge.core.errors import AppValidationError, NotFoundError

_KEY_RE = re.compile(r"^[a-f0-9]{32}\.[a-z0-9]{1,10}$")


class LocalStorage:
    def __init__(self, root: Path) -> None:
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def _path_for(self, key: str) -> Path:
        if not _KEY_RE.match(key):
            raise AppValidationError("Invalid storage key")
        path = (self.root / key).resolve()
        if not path.is_relative_to(self.root):
            raise AppValidationError("Invalid storage key")
        return path

    def save(self, data: bytes, extension: str) -> str:
        ext = extension.lower().lstrip(".")
        if not re.fullmatch(r"[a-z0-9]{1,10}", ext):
            raise AppValidationError("Unsupported file extension")
        key = f"{uuid.uuid4().hex}.{ext}"
        target = self._path_for(key)
        tmp = target.with_suffix(target.suffix + ".tmp")
        try:
            with open(tmp, "wb") as handle:
                handle.write(data)
            os.replace(tmp, target)
        finally:
            if tmp.exists():
                tmp.unlink(missing_ok=True)
        return key

    def read(self, key: str) -> bytes:
        path = self._path_for(key)
        if not path.is_file():
            raise NotFoundError("Stored document file not found")
        return path.read_bytes()

    def delete(self, key: str) -> None:
        path = self._path_for(key)
        path.unlink(missing_ok=True)

    def exists(self, key: str) -> bool:
        return self._path_for(key).is_file()
