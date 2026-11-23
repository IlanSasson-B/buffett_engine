"""Validación cruzada temporal para la Capa 2 (brief §6.2).

- `walk_forward_splits`: ventana expansiva — entrena con años <= T, valida
  en T+1, avanza. Con purga: se excluyen del train las filas cuyo horizonte
  del target (Target A mira 3 años adelante) se solapa con el periodo de
  validación, más un margen (embargo) de 1 año adicional.
- `group_kfold_splits`: K-fold agrupado por empresa (ninguna empresa aparece
  a la vez en train y validación del mismo fold) — mide generalización a
  EMPRESAS NUEVAS, en vez de AÑOS NUEVOS (que es lo que mide walk-forward).
- `final_holdout_split`: separa los últimos `holdout_years` años, para
  mirarlos una sola vez al final (brief: "holdout final intocable").
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.model_selection import GroupKFold

from src.features import YEARS_AHEAD

DEFAULT_EMBARGO_YEARS = 1


@dataclass
class Fold:
    name: str
    train_index: pd.Index
    test_index: pd.Index


def walk_forward_splits(
    dataset: pd.DataFrame,
    min_train_years: int = 5,
    label_horizon: int = YEARS_AHEAD,
    embargo_years: int = DEFAULT_EMBARGO_YEARS,
    year_col: str = "fiscal_year",
) -> list[Fold]:
    """Folds de ventana expansiva, un fold por año de validación.

    Purga: una fila de train con año `fy` se excluye si `fy + label_horizon
    + embargo_years >= test_year` — su label "ve" información de un periodo
    que se solapa (o casi) con el año que se está validando.
    """
    years = sorted(dataset[year_col].unique())
    folds: list[Fold] = []

    for i in range(min_train_years, len(years)):
        test_year = years[i]
        candidate_train_years = [y for y in years if y < test_year]
        if not candidate_train_years:
            continue

        purge_cutoff = test_year - label_horizon - embargo_years
        train_years = [y for y in candidate_train_years if y <= purge_cutoff]
        if not train_years:
            continue

        train_index = dataset.index[dataset[year_col].isin(train_years)]
        test_index = dataset.index[dataset[year_col] == test_year]
        if len(train_index) == 0 or len(test_index) == 0:
            continue

        folds.append(Fold(name=f"walk_forward_{test_year}", train_index=train_index, test_index=test_index))

    return folds


def group_kfold_splits(
    dataset: pd.DataFrame, n_splits: int = 5, group_col: str = "ticker"
) -> list[Fold]:
    """K-fold agrupado por empresa: generalización a EMPRESAS NUEVAS."""
    groups = dataset[group_col]
    n_groups = groups.nunique()
    n_splits = min(n_splits, n_groups)
    if n_splits < 2:
        return []

    gkf = GroupKFold(n_splits=n_splits)
    folds = []
    for i, (train_pos, test_pos) in enumerate(gkf.split(dataset, groups=groups)):
        folds.append(
            Fold(
                name=f"group_kfold_{i}",
                train_index=dataset.index[train_pos],
                test_index=dataset.index[test_pos],
            )
        )
    return folds


def walk_forward_splits_by_date(
    dataset: pd.DataFrame,
    period_col: str = "entry_year",
    entry_col: str = "entry_date",
    exit_col: str = "exit_date",
    min_train_periods: int = 3,
    embargo_days: int = 365,
) -> list[Fold]:
    """Walk-forward con purga por FECHAS reales, para ventanas solapadas (Target B).

    Fold = un periodo de prueba (ej. un año de entrada). Una fila de train
    solo se queda si su ventana de retorno cerró (`exit_date`) más
    `embargo_days` antes de la primera entrada del periodo de prueba — así
    ninguna ventana de train se solapa con, ni toca, el periodo validado.
    """
    embargo = pd.Timedelta(days=embargo_days)
    folds: list[Fold] = []
    for test_period in sorted(dataset[period_col].unique()):
        test_mask = dataset[period_col] == test_period
        first_test_entry = dataset.loc[test_mask, entry_col].min()
        train_mask = (dataset[period_col] < test_period) & (dataset[exit_col] + embargo < first_test_entry)
        if dataset.loc[train_mask, period_col].nunique() < min_train_periods:
            continue
        folds.append(
            Fold(
                name=f"walk_forward_{test_period}",
                train_index=dataset.index[train_mask],
                test_index=dataset.index[test_mask],
            )
        )
    return folds


def final_holdout_split_by_date(
    dataset: pd.DataFrame,
    holdout_periods: int = 2,
    period_col: str = "entry_year",
    entry_col: str = "entry_date",
    exit_col: str = "exit_date",
    embargo_days: int = 365,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Holdout final de los últimos `holdout_periods` periodos, con el pool de
    entrenamiento purgado por fechas igual que en `walk_forward_splits_by_date`."""
    periods = sorted(dataset[period_col].unique())
    if len(periods) <= holdout_periods:
        return dataset, dataset.iloc[0:0]
    cutoff = periods[-holdout_periods]
    holdout = dataset[dataset[period_col] >= cutoff]
    first_holdout_entry = holdout[entry_col].min()
    train_pool = dataset[
        (dataset[period_col] < cutoff)
        & (dataset[exit_col] + pd.Timedelta(days=embargo_days) < first_holdout_entry)
    ]
    return train_pool, holdout


def final_holdout_split(
    dataset: pd.DataFrame,
    holdout_years: int = 2,
    year_col: str = "fiscal_year",
    label_horizon: int = YEARS_AHEAD,
    embargo_years: int = DEFAULT_EMBARGO_YEARS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Separa los últimos `holdout_years` años como holdout final intocable."""
    years = sorted(dataset[year_col].unique())
    if len(years) <= holdout_years:
        return dataset, dataset.iloc[0:0]
    cutoff_year = years[-holdout_years]
    # purga: la etiqueta de un año de train no puede mirar dentro del holdout
    train = dataset[dataset[year_col] <= cutoff_year - label_horizon - embargo_years]
    holdout = dataset[dataset[year_col] >= cutoff_year]
    return train, holdout
