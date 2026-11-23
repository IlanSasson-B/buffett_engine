"""Cifras legibles para el reporte y la app."""
from __future__ import annotations

_UNITS = [(1e12, "T"), (1e9, "B"), (1e6, "M"), (1e3, "K")]


def format_dollars(value: float) -> str:
    """$10.6B, -$310M, $0."""
    sign, size = ("-" if value < 0 else ""), abs(value)
    for unit, suffix in _UNITS:
        # 0.9995: evita "$1,000M" cuando el redondeo alcanza la unidad siguiente
        if size >= unit * 0.9995:
            scaled = size / unit
            decimals = 2 if scaled < 9.995 else 1 if scaled < 99.95 else 0
            return f"{sign}${scaled:.{decimals}f}{suffix}"
    return f"{sign}${size:.0f}"
