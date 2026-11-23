"""Versión del motor: huella del código y la configuración que deciden los
resultados. Se calcula sola, así un reporte viejo se reconoce aunque nadie
recuerde subir un número de versión."""
from __future__ import annotations

import functools
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ENGINE_FILES = [
    *(f"src/{name}.py" for name in ("normalizer", "metrics", "scorer", "coherence", "red_flags", "windows", "industry", "eps", "prices")),
    *(f"config/{name}.json" for name in ("xbrl_tag_map", "plausible_ranges", "benchmarks", "cik_predecessors", "company_adjustments", "market_cap_bands")),
]
# forma del diccionario del reporte; los guardados con otra se muestran reducidos
REPORT_FORMAT = 2


@functools.lru_cache(maxsize=1)
def engine_version() -> str:
    digest = hashlib.sha256()
    for name in ENGINE_FILES:
        digest.update((ROOT / name).read_bytes())
    return f"beta-{digest.hexdigest()[:8]}"
