"""Sortea las empresas de la tercera tanda de verificación (semilla fija).

Excluye las ya verificadas y las que se usaron de ejemplo en fases anteriores.
Uso: python -m scripts.draw_verification_set
"""
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SEED = 20261123
SEEN = {"WMT", "JNJ", "DE", "KO", "XOM", "PG", "HD", "PEP", "CAT", "LLY", "MSFT", "AAPL", "MCO", "EFX", "TRU"}

if __name__ == "__main__":
    tickers = json.loads((ROOT / "config" / "ml_universe.json").read_text())["tickers"]
    pool = sorted(set(tickers) - SEEN)
    print("seed", SEED, "pool", len(pool), "drawn", random.Random(SEED).sample(pool, 5))
