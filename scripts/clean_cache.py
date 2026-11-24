"""Limpia la caché local hasta el límite de config/cache_policy.json y compacta el archivo.

    python -m scripts.clean_cache --dry-run   # solo dice qué borraría
    python -m scripts.clean_cache             # borra y compacta
    python -m scripts.clean_cache --max-mb 0  # deja solo los datos del estudio y los reportes guardados
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.cache_policy import CannotPrune, compact, prune
from src.db import EdgarCache


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--max-mb", type=float)
    args = parser.parse_args(argv)
    cache = EdgarCache()
    size = lambda: cache.db_path.stat().st_size / 1e6
    before = size()
    try:
        r = prune(cache, args.max_mb, args.dry_run)
    except CannotPrune as exc:
        print(f"nothing deleted: {exc}")
        return 1
    if not args.dry_run:
        compact(cache)
    print(f"{'would delete' if args.dry_run else 'deleted'} {r['deleted']} downloads ({r['freed_mb']:.0f} MB); "
          f"kept {r['kept_mb']:.0f} MB plus {r['protected_mb']:.0f} MB of study data; file {before:.0f} MB -> {size():.0f} MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
