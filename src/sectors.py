"""Sector amplio a partir del código SIC de la SEC (config/sic_sectors.json).

Solo se usa para DESGLOSAR resultados por sector (descriptivo). El target
relativo al sector queda para una fase siguiente.
"""
from __future__ import annotations

import json
from pathlib import Path

SIC_SECTORS_PATH = Path(__file__).resolve().parent.parent / "config" / "sic_sectors.json"


def load_sic_sectors(path: Path | str = SIC_SECTORS_PATH) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def sector_for(ticker: str, sic: str | int | None, mapping: dict | None = None) -> str:
    mapping = mapping or load_sic_sectors()
    return mapping.get("ticker_overrides", {}).get(ticker) or sector_for_sic(sic, mapping)


def sector_for_sic(sic: str | int | None, mapping: dict | None = None) -> str:
    mapping = mapping or load_sic_sectors()
    if sic is None or str(sic).strip() == "":
        return mapping.get("default", "Other")
    code = int(sic)
    for rule in mapping["rules"]:
        if any(lo <= code <= hi for lo, hi in rule["ranges"]):
            return rule["sector"]
    return mapping.get("default", "Other")
