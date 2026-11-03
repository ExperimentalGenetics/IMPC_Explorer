"""Assignment of control mice to mutant mice, reusable across plots,
export and other views (not specific to any single tab).

Two strategies are supported for "assigned controls" of one gene's
mutant mice at a given center/sex/parameter:

- "Global": all control mice at that center/sex.
- "Same week": only control mice measured (dob + per-parameter age) in a
  calendar week also observed among this gene's mutant mice.
"""

import logging

import anndata as ad
import numpy as np
import pandas as pd

from src.config import get_project_config
from src.data_loader import get_layer_data
from src.data_loader import get_layer_matrix

log = logging.getLogger(__name__)

_POINTS_COLUMNS = ["mouse_id", "sex", "cohort_type", "zygosity", "gene_symbol", "measurement_date", "value"]


def get_measurement_dates(adata: ad.AnnData, parameter: str, obs_mask: pd.Series) -> pd.Series:
    """Return the measurement date for each selected mouse, for one parameter.

    The measurement date is approximated as date of birth plus the
    per-parameter age (in days) recorded in the 'age' layer, since IMPC
    parameters are measured at varying ages rather than on a fixed date.

    Args:
        adata: The full AnnData object.
        parameter: Var index value of the parameter to compute dates for.
        obs_mask: Boolean Series selecting the desired obs rows.

    Returns:
        Series of Timestamps (NaT where dob or the age cell is missing),
        indexed like adata.obs restricted to obs_mask.
    """
    obs_idx = np.flatnonzero(obs_mask.to_numpy())
    var_pos = adata.var_names.get_loc(parameter)
    age_days = np.asarray(get_layer_matrix(adata, "age")[obs_idx, var_pos], dtype=float)
    dob = pd.to_datetime(adata.obs["dob"].iloc[obs_idx].astype(str), errors="coerce")
    measurement_date = dob + pd.to_timedelta(age_days, unit="D")
    return pd.Series(measurement_date.to_numpy(), index=adata.obs.index[obs_idx])


def _calendar_weeks(adata: ad.AnnData, parameter: str, obs_mask: pd.Series) -> pd.Series:
    """Return the ISO calendar week ("YYYY-WW") each mouse was measured at,
    for one parameter (see `get_measurement_dates`).
    """
    return get_measurement_dates(adata, parameter, obs_mask).dt.strftime("%G-%V")


def _sex_filter_values(sex: str | None) -> list[str]:
    """Return the concrete sex values to include for a sex filter.

    Args:
        sex: 'female', 'male', '(all)', or None. '(all)'/None means both.
    """
    if sex in (None, "(all)"):
        return ["female", "male"]
    return [sex]


def _build_points_df(
    adata: ad.AnnData,
    parameter: str,
    obs_mask: pd.Series,
    layer: str,
) -> pd.DataFrame:
    """Return per-mouse points (see `_POINTS_COLUMNS`) for one parameter/layer,
    restricted to obs_mask and non-missing value/date. Includes cohort_type,
    zygosity and gene_symbol so callers can build a full hover tooltip.
    """
    obs_idx = np.flatnonzero(obs_mask.to_numpy())
    values_df = get_layer_data(adata, [parameter], obs_mask, layer)
    dates = get_measurement_dates(adata, parameter, obs_mask)
    points_df = pd.DataFrame(
        {
            "mouse_id": adata.obs["mouse_id"].iloc[obs_idx].to_numpy(),
            "sex": adata.obs["sex"].iloc[obs_idx].to_numpy(),
            "cohort_type": adata.obs["cohort_type"].iloc[obs_idx].to_numpy(),
            "zygosity": adata.obs["zygosity"].iloc[obs_idx].to_numpy(),
            "gene_symbol": adata.obs["gene_symbol"].iloc[obs_idx].to_numpy(),
            "measurement_date": dates.to_numpy(),
            "value": values_df[parameter].to_numpy(),
        }
    )
    return points_df.dropna(subset=["value", "measurement_date"])


def get_control_points(
    adata: ad.AnnData,
    parameter: str,
    center: str,
    sex: str | None,
    layer: str,
) -> pd.DataFrame:
    """Return all control mice's points for a parameter/center (no gene
    restriction, no week matching).

    Args:
        adata: The full AnnData object.
        parameter: Var index value of the parameter to read.
        center: Center to select.
        sex: 'female', 'male', or '(all)'/None for both.
        layer: 'X' for original values or a key in adata.layers.

    Returns:
        DataFrame with columns 'mouse_id', 'sex', 'measurement_date', 'value'.
    """
    mask = (
        (adata.obs["center"] == center)
        & (adata.obs["cohort_type"] == get_project_config().global_config.control_cohort)
        & adata.obs["sex"].isin(_sex_filter_values(sex))
    )
    obs_mask = pd.Series(mask.to_numpy(), index=adata.obs.index)
    return _build_points_df(adata, parameter, obs_mask, layer)


def get_mutant_points(
    adata: ad.AnnData,
    parameter: str,
    gene: str,
    center: str,
    sex: str | None,
    layer: str,
    zygosities: list[str] | None = None,
) -> pd.DataFrame:
    """Return one gene's mutant-mice points for a parameter/center.

    Args:
        adata: The full AnnData object.
        parameter: Var index value of the parameter to read.
        gene: Gene symbol to select.
        center: Center to select.
        sex: 'female', 'male', or '(all)'/None for both.
        layer: Configured global layer key.
        zygosities: Selected mutant zygosities; None or an empty list
            keeps all zygosities.

    Returns:
        DataFrame with columns 'mouse_id', 'sex', 'measurement_date', 'value'.
    """
    mask = (
        (adata.obs["gene_symbol"] == gene)
        & (adata.obs["center"] == center)
        & (adata.obs["cohort_type"] == get_project_config().global_config.mutant_cohort)
        & adata.obs["sex"].isin(_sex_filter_values(sex))
    )
    if zygosities:
        mask = mask & adata.obs["zygosity"].isin(zygosities)
    obs_mask = pd.Series(mask.to_numpy(), index=adata.obs.index)
    return _build_points_df(adata, parameter, obs_mask, layer)


def get_same_week_control_points(
    adata: ad.AnnData,
    parameter: str,
    gene: str,
    center: str,
    sex: str | None,
    layer: str,
    zygosities: list[str] | None = None,
) -> pd.DataFrame:
    """Return control-mice points restricted to weeks also measured for one
    gene's mutant mice, for a parameter/center.

    The reference calendar weeks come only from this gene's mutant
    mice (not all mutant mice at the center), both to keep the control
    group roughly the same order of magnitude as the mutant group and
    to keep the lookup cheap. Matching is done per sex (a female mutant's
    week is matched against female controls, and likewise for males).

    Args:
        adata: The full AnnData object.
        parameter: Var index value of the parameter to read.
        gene: Gene symbol whose mutant mice define the reference weeks.
        center: Center to select.
        sex: 'female', 'male', or '(all)'/None for both.
        layer: Configured global layer key.
        zygosities: Selected mutant zygosities used to identify
            time-matched control weeks.

    Returns:
        DataFrame with columns 'mouse_id', 'sex', 'measurement_date', 'value'.
    """
    frames: list[pd.DataFrame] = []
    for one_sex in _sex_filter_values(sex):
        mutant_mask = (
            (adata.obs["gene_symbol"] == gene)
            & (adata.obs["center"] == center)
            & (adata.obs["sex"] == one_sex)
            & (adata.obs["cohort_type"] == get_project_config().global_config.mutant_cohort)
        )
        if zygosities:
            mutant_mask = mutant_mask & adata.obs["zygosity"].isin(zygosities)
        control_mask = (
            (adata.obs["center"] == center)
            & (adata.obs["sex"] == one_sex)
            & (adata.obs["cohort_type"] == get_project_config().global_config.control_cohort)
        )
        mutant_weeks = set(_calendar_weeks(adata, parameter, mutant_mask).dropna())
        control_weeks = _calendar_weeks(adata, parameter, control_mask)
        matched_index = control_weeks[control_weeks.isin(mutant_weeks)].index

        matched_mask = pd.Series(adata.obs.index.isin(matched_index), index=adata.obs.index)
        frames.append(_build_points_df(adata, parameter, matched_mask, layer))

    if not frames:
        return pd.DataFrame(columns=_POINTS_COLUMNS)
    return pd.concat(frames, ignore_index=True)


def get_mutant_values(
    adata: ad.AnnData,
    parameter: str,
    gene: str,
    center: str,
    sex: str,
    layer: str,
) -> pd.Series:
    """Return one gene's mutant-mice values for a parameter/center/sex.

    Args:
        adata: The full AnnData object.
        parameter: Var index value of the parameter to read.
        gene: Gene symbol to select.
        center: Center to select.
        sex: Sex to select ('female' or 'male').
        layer: 'X' for original values or a key in adata.layers.

    Returns:
        Non-missing parameter values for matching mice.
    """
    return get_mutant_points(adata, parameter, gene, center, sex, layer)["value"]


def get_assigned_controls_global(
    adata: ad.AnnData,
    parameter: str,
    center: str,
    sex: str,
    layer: str,
) -> pd.Series:
    """Return all control-mice values for a parameter/center/sex (no gene restriction).

    Args:
        adata: The full AnnData object.
        parameter: Var index value of the parameter to read.
        center: Center to select.
        sex: Sex to select ('female' or 'male').
        layer: 'X' for original values or a key in adata.layers.

    Returns:
        Non-missing parameter values for matching control mice.
    """
    return get_control_points(adata, parameter, center, sex, layer)["value"]


def get_assigned_controls_same_week(
    adata: ad.AnnData,
    parameter: str,
    gene: str,
    center: str,
    sex: str,
    layer: str,
) -> pd.Series:
    """Return control-mice values restricted to weeks also measured for one
    gene's mutant mice, for a parameter/center/sex.

    Args:
        adata: The full AnnData object.
        parameter: Var index value of the parameter to read.
        gene: Gene symbol whose mutant mice define the reference weeks.
        center: Center to select.
        sex: Sex to select ('female' or 'male').
        layer: 'X' for original values or a key in adata.layers.

    Returns:
        Non-missing parameter values for matching, week-restricted control mice.
    """
    return get_same_week_control_points(adata, parameter, gene, center, sex, layer)["value"]


def get_assigned_controls(
    adata: ad.AnnData,
    method: str,
    parameter: str,
    gene: str,
    center: str,
    sex: str,
    layer: str,
) -> pd.Series:
    """Return assigned control-mice values using the selected strategy.

    Args:
        adata: The full AnnData object.
        method: 'Same week' or 'Global'.
        parameter: Var index value of the parameter to read.
        gene: Gene symbol whose mutant mice define the reference weeks
            (only used for 'Same week').
        center: Center to select.
        sex: Sex to select ('female' or 'male').
        layer: 'X' for original values or a key in adata.layers.

    Returns:
        Non-missing parameter values for the assigned control mice.
    """
    if method == "same_week":
        return get_assigned_controls_same_week(adata, parameter, gene, center, sex, layer)
    return get_assigned_controls_global(adata, parameter, center, sex, layer)
