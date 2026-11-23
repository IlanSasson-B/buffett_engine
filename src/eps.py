"""EPS diluido anual en una sola base de acciones (la de hoy).

companyfacts mezcla bases: cada año queda con el valor del último filing que lo
incluyó, y los filings anteriores a un split no se reexpresan (WMT pasaba de
4.75 a 1.62 sin que cayera la utilidad). Cada EPS se divide entre los splits
posteriores a la fecha de SU filing.
"""
from __future__ import annotations

import pandas as pd

from src.normalizer import annual_rows, load_tag_map
from src.prices import split_factor_after


def split_adjusted_eps(company_facts: dict, daily: pd.DataFrame, tag_map: dict | None = None) -> pd.DataFrame:
    """Indexado por fiscal_year: `end`, `eps_reported`, `split_factor`, `eps`."""
    rows = annual_rows(company_facts, "eps_diluted", tag_map or load_tag_map())
    columns = ["end", "eps_reported", "split_factor", "eps"]
    if rows.empty or daily.empty:
        return pd.DataFrame(columns=columns)
    out = []
    for row in rows.itertuples():
        factor = split_factor_after(daily, pd.Timestamp(row.filed))
        if factor is None:
            factor = 1.0  # filing posterior al último precio: no puede haber split después
        out.append(
            {"fiscal_year": row.fiscal_year, "end": row.end, "eps_reported": row.val,
             "split_factor": factor, "eps": row.val / factor}
        )
    return pd.DataFrame(out).set_index("fiscal_year")[columns]
