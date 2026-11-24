"""Congela los datos que lee la regresión (una vez): caché local -> frozen/regression/.

    python -m scripts.freeze_regression_data "motivo"

Corre la foto de la regresión sobre la caché local anotando cada clave que lee y copia
exactamente esas. Si ya hay una copia no la pisa: para cambiarla hay que borrar a mano
frozen/regression/ y volver a aceptar la base (check_regression --accept).
"""
from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts import check_regression as cr
from src.db import EdgarCache
from src.frozen import FROZEN_DIR, FrozenDataError, freeze


class RecordingCache(EdgarCache):
    """Anota lo que se lee. Nunca vence y no deja ir a la red."""

    def __init__(self, **kwargs):
        super().__init__(ttl_seconds=cr.OFFLINE_TTL, **kwargs)
        self.read: dict[str, tuple[float, str]] = {}

    def get(self, key):
        row = self._conn.execute("SELECT fetched_at, payload FROM edgar_cache WHERE key = ?", (key,)).fetchone()
        if row is None:
            raise FrozenDataError(f"{key} is not in the local cache: nothing frozen")
        self.read[key] = (row[0], row[1])
        return super().get(key)


def main(argv: list[str]) -> int:
    if not argv or not argv[0].strip():
        print("a reason is needed")
        return 2
    cache = RecordingCache()
    cr.snapshot(cache)
    manifest = freeze(cache.read, FROZEN_DIR, argv[0], str(date.today()))
    size = sum(p.stat().st_size for p in FROZEN_DIR.iterdir()) / 1e6
    print(f"{len(manifest['entries'])} downloads frozen in {FROZEN_DIR} ({size:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
