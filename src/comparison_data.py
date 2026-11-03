"""Paired per-mouse data preparation for the Comparison tab."""

import anndata as ad
import numpy as np
import pandas as pd

from src.config import get_project_config
from src.controls import (
    get_control_points,
    get_measurement_dates,
    get_mutant_points,
    get_same_week_control_points,
)
from src.data_loader import get_layer_data

COMPARISON_COLUMNS = [
    "mouse_id",
    "gene_symbol",
    "center",
    "sex",
    "cohort_type",
    "zygosity",
    "parameter_1_value",
    "parameter_2_value",
    "parameter_1_date",
    "parameter_2_date",
]

COMPARISON_BOXPLOT_COLUMNS = [
    "mouse_id",
    "sex",
    "cohort_type",
    "zygosity",
    "value",
]

PARALLEL_METADATA_COLUMNS = [
    "mouse_id",
    "gene_symbol",
    "center",
    "sex",
    "cohort_type",
    "zygosity",
]

_REQUIRED_OBS_COLUMNS = {
    "dob",
    "mouse_id",
    "gene_symbol",
    "center",
    "sex",
    "cohort_type",
    "zygosity",
}


def _same_week_control_mouse_ids(
    adata: ad.AnnData,
    gene: str,
    center: str,
    parameters: list[str],
    layer: str,
    zygosities: list[str],
) -> set[str]:
    """Return control mouse IDs matched to the gene for every parameter.

    Same-week matching is parameter-specific. Intersecting the sets
    ensures that every returned control is valid for every requested axis.

    Args:
        adata: Complete AnnData resource.
        gene: Selected mutant gene symbol.
        center: Selected phenotyping centre.
        parameters: Parameters whose matched-control sets are intersected.
        layer: Configured data-layer key.
        zygosities: Active mutant zygosity filters.

    Returns:
        String representations of control mouse IDs present in all
        parameter-specific matched-control sets. An empty parameter list
        yields an empty set.
    """
    control_id_sets = [
        set(
            get_same_week_control_points(
                adata,
                parameter,
                gene,
                center,
                "(all)",
                layer,
                zygosities,
            )["mouse_id"].astype(str)
        )
        for parameter in parameters
    ]
    if not control_id_sets:
        return set()
    return set.intersection(*control_id_sets)


def build_comparison_dataframe(
    adata: ad.AnnData,
    gene: str,
    center: str,
    parameter_1: str,
    parameter_2: str,
    layer: str,
    control_method: str,
    sexes: list[str],
    cohort_types: list[str],
    zygosities: list[str],
) -> pd.DataFrame:
    """Build paired parameter values and metadata for one gene-centre pair.

    Mutant mice are restricted to the selected gene and centre. Controls are
    selected at the same centre according to the active control-assignment
    method. Only mice with finite values for both parameters are retained.

    Args:
        adata: Complete AnnData resource.
        gene: Selected mutant gene symbol.
        center: Selected phenotyping centre.
        parameter_1: Parameter shown on the x-axis.
        parameter_2: Parameter shown on the y-axis.
        layer: Configured data-layer key.
        control_method: Either ``global`` or ``same_week``.
        sexes: Active sidebar sex filters; an empty list keeps all sexes.
        cohort_types: Active sidebar cohort filters; an empty list keeps all cohorts.
        zygosities: Active mutant zygosity filters; an empty list keeps all.

    Returns:
        New DataFrame containing mouse metadata, two paired values and their
        parameter-specific measurement dates.

    Raises:
        ValueError: If parameters are identical, required metadata are missing,
            or the control method is unsupported.
    """
    if parameter_1 == parameter_2:
        raise ValueError("Comparison parameters must be different.")

    missing_obs_columns = _REQUIRED_OBS_COLUMNS - set(adata.obs.columns)
    if missing_obs_columns:
        missing = ", ".join(sorted(missing_obs_columns))
        raise ValueError(f"AnnData observation metadata are missing: {missing}.")

    config = get_project_config()
    control_cohort = config.global_config.control_cohort
    mutant_cohort = config.global_config.mutant_cohort

    mutant_mask = (
        (adata.obs["gene_symbol"].astype(str) == gene)
        & (adata.obs["center"].astype(str) == center)
        & (adata.obs["cohort_type"].astype(str) == mutant_cohort)
    )
    if sexes:
        mutant_mask = mutant_mask & adata.obs["sex"].isin(sexes)
    if zygosities:
        mutant_mask = mutant_mask & adata.obs["zygosity"].isin(zygosities)

    control_mask = (
        (adata.obs["center"].astype(str) == center)
        & (adata.obs["cohort_type"].astype(str) == control_cohort)
    )
    if sexes:
        control_mask = control_mask & adata.obs["sex"].isin(sexes)

    if control_method == "same_week":
        matched_control_ids = _same_week_control_mouse_ids(
            adata,
            gene,
            center,
            [parameter_1, parameter_2],
            layer,
            zygosities,
        )
        control_mask = control_mask & adata.obs["mouse_id"].astype(str).isin(
            matched_control_ids
        )
    elif control_method != "global":
        raise ValueError(f"Unsupported control method: {control_method}.")

    show_mutants = not cohort_types or mutant_cohort in cohort_types
    show_controls = not cohort_types or control_cohort in cohort_types
    selected_mask = pd.Series(False, index=adata.obs.index)
    if show_mutants:
        selected_mask = selected_mask | pd.Series(mutant_mask.to_numpy(), index=adata.obs.index)
    if show_controls:
        selected_mask = selected_mask | pd.Series(control_mask.to_numpy(), index=adata.obs.index)

    if not selected_mask.any():
        return pd.DataFrame(columns=COMPARISON_COLUMNS)

    values = get_layer_data(
        adata,
        [parameter_1, parameter_2],
        selected_mask,
        layer,
    ).rename(
        columns={
            parameter_1: "parameter_1_value",
            parameter_2: "parameter_2_value",
        }
    )
    value_columns = ["parameter_1_value", "parameter_2_value"]
    values = values.assign(
        **{column: pd.to_numeric(values[column], errors="coerce") for column in value_columns}
    )
    values = values.replace([np.inf, -np.inf], np.nan).dropna(subset=value_columns)
    if values.empty:
        return pd.DataFrame(columns=COMPARISON_COLUMNS)

    metadata_columns = sorted(_REQUIRED_OBS_COLUMNS - {"dob"})
    metadata = adata.obs.loc[values.index, metadata_columns].copy()
    parameter_1_dates = get_measurement_dates(adata, parameter_1, selected_mask).reindex(
        values.index
    )
    parameter_2_dates = get_measurement_dates(adata, parameter_2, selected_mask).reindex(
        values.index
    )
    comparison_df = metadata.assign(
        parameter_1_value=values["parameter_1_value"],
        parameter_2_value=values["parameter_2_value"],
        parameter_1_date=parameter_1_dates,
        parameter_2_date=parameter_2_dates,
    )
    return comparison_df.loc[:, COMPARISON_COLUMNS].reset_index(drop=True)


def build_comparison_boxplot_dataframe(
    adata: ad.AnnData,
    gene: str,
    center: str,
    parameter: str,
    layer: str,
    control_method: str,
    sexes: list[str],
    cohort_types: list[str],
    zygosities: list[str],
) -> pd.DataFrame:
    """Build all independently available values for one marginal boxplot.

    Unlike ``build_comparison_dataframe``, this function does not require a
    second parameter to be present for the same mouse. Control assignment is
    therefore performed separately for the supplied parameter.

    Args:
        adata: Complete AnnData resource.
        gene: Selected mutant gene symbol.
        center: Selected phenotyping centre.
        parameter: Parameter represented by the boxplot.
        layer: Configured data-layer key.
        control_method: Either ``global`` or ``same_week``.
        sexes: Active sidebar sex filters; an empty list keeps all sexes.
        cohort_types: Active sidebar cohort filters; an empty list keeps all cohorts.
        zygosities: Active mutant zygosity filters; an empty list keeps all.

    Returns:
        New DataFrame with one independently available value per mouse.

    Raises:
        ValueError: If the control method is unsupported.
    """
    config = get_project_config().global_config
    mutant_points = get_mutant_points(
        adata,
        parameter,
        gene,
        center,
        "(all)",
        layer,
        zygosities,
    )
    if control_method == "same_week":
        control_points = get_same_week_control_points(
            adata,
            parameter,
            gene,
            center,
            "(all)",
            layer,
            zygosities,
        )
    elif control_method == "global":
        control_points = get_control_points(
            adata,
            parameter,
            center,
            "(all)",
            layer,
        )
    else:
        raise ValueError(f"Unsupported control method: {control_method}.")

    frames: list[pd.DataFrame] = []
    if not cohort_types or config.mutant_cohort in cohort_types:
        frames.append(mutant_points)
    if not cohort_types or config.control_cohort in cohort_types:
        frames.append(control_points)
    if not frames:
        return pd.DataFrame(columns=COMPARISON_BOXPLOT_COLUMNS)

    boxplot_df = pd.concat(frames, ignore_index=True)
    if sexes:
        boxplot_df = boxplot_df.loc[boxplot_df["sex"].isin(sexes)].copy()
    boxplot_df = boxplot_df.assign(
        value=pd.to_numeric(boxplot_df["value"], errors="coerce")
    ).replace([np.inf, -np.inf], np.nan)
    boxplot_df = boxplot_df.dropna(subset=["value"])
    return boxplot_df.loc[:, COMPARISON_BOXPLOT_COLUMNS].reset_index(drop=True)


def build_parallel_plot_dataframe(
    adata: ad.AnnData,
    gene: str,
    center: str,
    parameters: list[str],
    layer: str,
    control_method: str,
    sexes: list[str],
    cohort_types: list[str],
    zygosities: list[str],
) -> pd.DataFrame:
    """Build complete per-mouse trajectories across selected parameters.

    Args:
        adata: Complete AnnData resource.
        gene: Selected mutant gene symbol.
        center: Selected phenotyping centre.
        parameters: Ordered parameter IDs represented by the parallel axes.
        layer: Configured standardised data-layer key.
        control_method: Either ``global`` or ``same_week``.
        sexes: Active sidebar sex filters; an empty list keeps all sexes.
        cohort_types: Active sidebar cohort filters; an empty list keeps all cohorts.
        zygosities: Active mutant zygosity filters; an empty list keeps all.

    Returns:
        New wide DataFrame containing mouse metadata followed by parameter
        columns in the requested order. Only complete finite trajectories are
        retained.

    Raises:
        ValueError: If fewer than two distinct parameters are supplied, required
            metadata are missing, or the control method is unsupported.
    """
    if len(parameters) < 2 or len(set(parameters)) != len(parameters):
        raise ValueError("Parallel plots require at least two distinct parameters.")

    missing_obs_columns = _REQUIRED_OBS_COLUMNS - set(adata.obs.columns)
    if missing_obs_columns:
        missing = ", ".join(sorted(missing_obs_columns))
        raise ValueError(f"AnnData observation metadata are missing: {missing}.")

    config = get_project_config().global_config
    mutant_mask = (
        (adata.obs["gene_symbol"].astype(str) == gene)
        & (adata.obs["center"].astype(str) == center)
        & (adata.obs["cohort_type"].astype(str) == config.mutant_cohort)
    )
    if sexes:
        mutant_mask = mutant_mask & adata.obs["sex"].isin(sexes)
    if zygosities:
        mutant_mask = mutant_mask & adata.obs["zygosity"].isin(zygosities)

    control_mask = (
        (adata.obs["center"].astype(str) == center)
        & (adata.obs["cohort_type"].astype(str) == config.control_cohort)
    )
    if sexes:
        control_mask = control_mask & adata.obs["sex"].isin(sexes)

    if control_method == "same_week":
        matched_control_ids = _same_week_control_mouse_ids(
            adata,
            gene,
            center,
            parameters,
            layer,
            zygosities,
        )
        control_mask = control_mask & adata.obs["mouse_id"].astype(str).isin(
            matched_control_ids
        )
    elif control_method != "global":
        raise ValueError(f"Unsupported control method: {control_method}.")

    selected_mask = pd.Series(False, index=adata.obs.index)
    if not cohort_types or config.mutant_cohort in cohort_types:
        selected_mask = selected_mask | pd.Series(mutant_mask.to_numpy(), index=adata.obs.index)
    if not cohort_types or config.control_cohort in cohort_types:
        selected_mask = selected_mask | pd.Series(control_mask.to_numpy(), index=adata.obs.index)
    if not selected_mask.any():
        return pd.DataFrame(columns=PARALLEL_METADATA_COLUMNS + parameters)

    values = get_layer_data(adata, parameters, selected_mask, layer)
    values = values.assign(
        **{column: pd.to_numeric(values[column], errors="coerce") for column in parameters}
    )
    values = values.replace([np.inf, -np.inf], np.nan).dropna(subset=parameters)
    if values.empty:
        return pd.DataFrame(columns=PARALLEL_METADATA_COLUMNS + parameters)

    metadata = adata.obs.loc[values.index, PARALLEL_METADATA_COLUMNS].copy()
    parallel_df = pd.concat([metadata, values.loc[:, parameters]], axis=1)
    return parallel_df.loc[:, PARALLEL_METADATA_COLUMNS + parameters].reset_index(drop=True)
