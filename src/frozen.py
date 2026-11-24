"""Copia congelada y de solo lectura de los datos que lee la regresión.

Está en frozen/regression/ (un .json.gz por clave y un manifiesto con huellas),
separada de la caché de la app: analizar una empresa en la app no la cambia.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import re
import stat
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FROZEN_DIR = ROOT / "frozen" / "regression"
READ_ONLY = stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH


class FrozenDataError(RuntimeError):
    """Se pidió un dato que no está congelado, uno que no coincide con su huella, o se intentó escribir."""


class FrozenCache:
    """Misma interfaz que EdgarCache, sin red y sin escritura. No vence."""

    def __init__(self, directory: Path | str = FROZEN_DIR):
        self.directory = Path(directory)
        path = self.directory / "manifest.json"
        if not path.exists():
            raise FrozenDataError(f"{path} not found: run python -m scripts.freeze_regression_data")
        self.manifest = json.loads(path.read_text(encoding="utf-8"))

    def get(self, key: str) -> dict:
        entry = self.manifest["entries"].get(key)
        if entry is None:
            # sin esto el cliente iría a la red y mezclaría datos nuevos
            raise FrozenDataError(f"{key} is not in the frozen copy")
        raw = gzip.decompress((self.directory / entry["file"]).read_bytes())
        if hashlib.sha256(raw).hexdigest() != entry["sha256"]:
            raise FrozenDataError(f"{key} does not match its fingerprint in the manifest")
        return json.loads(raw)

    def set(self, key: str, endpoint: str, payload: dict) -> None:
        raise FrozenDataError(f"the frozen copy is read-only (tried to write {key})")


def freeze(payloads: dict[str, tuple[float, str]], directory: Path, reason: str, when: str) -> dict:
    """Escribe la copia. `payloads`: clave → (fecha de descarga, JSON). No pisa una copia existente."""
    if (directory / "manifest.json").exists():
        raise FrozenDataError(f"{directory} already holds a frozen copy")
    directory.mkdir(parents=True, exist_ok=True)
    entries = {}
    for key, (fetched_at, text) in sorted(payloads.items()):
        raw = text.encode()
        name = re.sub(r"[^A-Za-z0-9._-]", "_", key) + ("" if key.endswith(".json") else ".json") + ".gz"
        path = directory / name
        path.write_bytes(gzip.compress(raw, compresslevel=9, mtime=0))
        os.chmod(path, READ_ONLY)
        entries[key] = {"file": name, "sha256": hashlib.sha256(raw).hexdigest(), "fetched_at": fetched_at}
    manifest = {"frozen_on": when, "reason": reason, "entries": entries}
    path = directory / "manifest.json"
    path.write_text(json.dumps(manifest, indent=1))
    os.chmod(path, READ_ONLY)
    return manifest
