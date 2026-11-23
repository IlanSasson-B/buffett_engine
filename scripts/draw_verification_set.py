"""Sortea las empresas de cada tanda de verificación (semilla fija).

Excluye las ya verificadas, las de ejemplo de fases anteriores y (tanda 4) las
que sirvieron para diseñar una regla del motor.
Uso: python -m scripts.draw_verification_set [3|4]
"""
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SEEN = {"WMT", "JNJ", "DE", "KO", "XOM", "PG", "HD", "PEP", "CAT", "LLY", "MSFT", "AAPL", "MCO", "EFX", "TRU"}
DRAWS = {
    "3": {"seed": 20261123, "seen": SEEN},
    # SET 3 y empresas cuyas etiquetas se miraron al diseñar reglas (D&A: CRM, MCD, TGT; utilidad neta: TGT, ABBV)
    "4": {"seed": 20261124, "seen": SEEN | {"SPGI", "TXN", "ORCL", "CSCO", "CVX", "CRM", "MCD", "TGT", "ABBV"}},
}


def draw(which: str) -> tuple[int, int, list[str]]:
    cfg = DRAWS[which]
    tickers = json.loads((ROOT / "config" / "ml_universe.json").read_text())["tickers"]
    pool = sorted(set(tickers) - cfg["seen"])
    return cfg["seed"], len(pool), random.Random(cfg["seed"]).sample(pool, 5)


if __name__ == "__main__":
    seed, size, drawn = draw(sys.argv[1] if len(sys.argv) > 1 else "4")
    print("seed", seed, "pool", size, "drawn", drawn)
