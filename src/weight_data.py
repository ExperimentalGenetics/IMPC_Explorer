"""Data extraction for the "Weight curves" tab: per-animal body-weight
trajectories aggregated by age-week, for one gene-center pair."""

import logging

import anndata as ad
import numpy as np
import pandas as pd

from src.config import get_project_config
from src.data_loader import get_layer_matrix

log = logging.getLogger(__name__)

_CELL_COLUMNS = ["mouse_id", "sex", "cohort_type", "dob", "age_days", "weight_g"]


def list_centers_for_gene(adata: ad.AnnData, gene: str) -> list[str]:
    """Return sorted centers where the given gene has mouse data."""
    mask = adata.obs["gene_symbol"] == gene
    return sorted(adata.obs.loc[mask, "center"].astype(str).unique().tolist())


def _animal_age_weight_cells(adata: ad.AnnData, obs_mask: pd.Series) -> pd.DataFrame:
    """Return one row per finite (age, weight) cell, across all parameters,
    for the selected animals.

    Args:
        adata: The full AnnData object.
        obs_mask: Boolean Series selecting the desired obs rows.

    Returns:
        DataFrame with columns 'mouse_id', 'sex', 'cohort_type', 'dob',
        'age_days', 'weight_g'. Empty (with these columns) if the
        'age'/'weight' layers are unavailable or no finite pairs exist.
    """
    config = get_project_config().global_config
    age_layer_name = config.layers["age"]
    weight_layer_name = config.layers["weight"]
    if age_layer_name not in adata.layers or weight_layer_name not in adata.layers:
        return pd.DataFrame(columns=_CELL_COLUMNS)

    row_positions = np.flatnonzero(obs_mask.to_numpy())
    if row_positions.size == 0:
        return pd.DataFrame(columns=_CELL_COLUMNS)

    age_matrix = np.asarray(get_layer_matrix(adata, "age")[row_positions, :], dtype=float)
    weight_matrix = np.asarray(get_layer_matrix(adata, "weight")[row_positions, :], dtype=float)
    valid_mask = np.isfinite(age_matrix) & np.isfinite(weight_matrix)
    local_rows, _ = np.nonzero(valid_mask)
    if local_rows.size == 0:
        return pd.DataFrame(columns=_CELL_COLUMNS)

    selected_obs_df = adata.obs.iloc[row_positions].reset_index(drop=True)
    cells_df = selected_obs_df.iloc[local_rows].loc[:, ["mouse_id", "sex", "cohort_type", "dob"]]
    cells_df = cells_df.reset_index(drop=True).assign(
        dob=lambda frame: pd.to_datetime(frame["dob"].astype(str), errors="coerce"),
        age_days=age_matrix[valid_mask],
        weight_g=weight_matrix[valid_mask],
    )
    return cells_df


def _birth_weeks(cells: pd.DataFrame) -> pd.Series:
    """Return the ISO calendar week ('YYYY-WW') of each row's dob.

    dob is constant per mouse, so filtering cells by birth week acts as a
    whole-animal filter (a mouse's cells are either all in or all out).
    """
    if cells.empty:
        return pd.Series([], dtype="object", index=cells.index)
    return cells["dob"].dt.strftime("%G-%V")


def get_weight_trajectory_points(
    adata: ad.AnnData,
    gene: str,
    center: str,
    control_method: str,
    sexes: list[str],
    zygosities: list[str],
) -> pd.DataFrame:
    """Return per-animal, per-age-week aggregated weight points for one
    gene's mutant mice and their assigned controls.

    Every (age, weight) cell across all parameter columns contributes one
    observation per animal; observations are grouped into integer age-weeks
    (age_days // 7), keeping the maximum weight per animal and age-week.

    For control_method == "Same week", a control animal is only included if
    its birth week (dob, ISO calendar week) matches at least one of the
    gene's mutant animals' birth weeks - a whole-animal filter, not a
    per-observation one. For "Global", all control observations at the
    center are kept.

    Args:
        adata: The full AnnData object.
        gene: Gene symbol whose mutant mice define the mutant group.
        center: Center to select.
        control_method: Configured control-method key.
        sexes: Selected sexes; an empty list keeps all sexes.
        zygosities: Selected mutant zygosities; an empty list keeps all.

    Returns:
        DataFrame with columns 'mouse_id', 'sex', 'cohort_type', 'age_week',
        'weight_g', one row per animal per occupied age-week.
    """
    result_columns = ["mouse_id", "sex", "cohort_type", "age_week", "weight_g"]

    mutant_mask = (
        (adata.obs["gene_symbol"] == gene)
        & (adata.obs["center"] == center)
        & (adata.obs["cohort_type"] == get_project_config().global_config.mutant_cohort)
    )
    control_mask = (
        (adata.obs["center"] == center)
        & (adata.obs["cohort_type"] == get_project_config().global_config.control_cohort)
    )
    if sexes:
        sex_mask = adata.obs["sex"].isin(sexes)
        mutant_mask = mutant_mask & sex_mask
        control_mask = control_mask & sex_mask
    if zygosities:
        mutant_mask = mutant_mask & adata.obs["zygosity"].isin(zygosities)

    mutant_cells = _animal_age_weight_cells(
        adata, pd.Series(mutant_mask.to_numpy(), index=adata.obs.index)
    )
    control_cells = _animal_age_weight_cells(
        adata, pd.Series(control_mask.to_numpy(), index=adata.obs.index)
    )

    if control_method == "same_week":
        mutant_birth_weeks = set(_birth_weeks(mutant_cells).dropna())
        control_cells = control_cells.loc[_birth_weeks(control_cells).isin(mutant_birth_weeks)]

    cells = pd.concat([mutant_cells, control_cells], ignore_index=True)
    if cells.empty:
        return pd.DataFrame(columns=result_columns)

    age_week_days = get_project_config().global_config.age_week_days
    cells = cells.assign(age_week=(cells["age_days"] // age_week_days).astype(int))
    aggregated = (
        cells.groupby(["mouse_id", "sex", "cohort_type", "age_week"], observed=True)["weight_g"]
        .max()
        .reset_index()
    )
    return aggregated
