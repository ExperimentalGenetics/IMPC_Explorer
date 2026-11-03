"""CSV export for filtered IMPC data."""

import logging
from datetime import datetime

import anndata as ad
import pandas as pd

from src.data_loader import get_layer_data

log = logging.getLogger(__name__)


def build_export_dataframe(
    adata: ad.AnnData,
    obs_mask: pd.Series,
    var_indices: list[str],
    layer: str,
) -> pd.DataFrame:
    """Assemble a flat DataFrame combining obs metadata and measurement values.

    Args:
        adata: The full AnnData object.
        obs_mask: Boolean Series selecting the desired obs rows.
        var_indices: List of var index values (parameter IDs) to include.
        layer: 'X' for original values or a key in adata.layers.

    Returns:
        DataFrame with obs metadata columns followed by one column per parameter.
    """
    obs_subset = adata.obs.loc[obs_mask].copy()
    measurements = get_layer_data(adata, var_indices, obs_mask, layer)

    # Prefix the var index (parameter ID) to work_name: work_name/description
    # alone are not guaranteed unique across parameters, which would otherwise
    # produce duplicate column names.
    rename_map = {
        v: f"{v}_{adata.var.loc[v, 'work_name']}" for v in var_indices if v in adata.var_names
    }
    measurements = measurements.rename(columns=rename_map)

    combined = pd.concat([obs_subset.reset_index(drop=True),
                          measurements.reset_index(drop=True)], axis=1)
    log.info("Export DataFrame: %d rows × %d columns", *combined.shape)
    return combined


def build_weight_trajectory_export_dataframe(
    adata: ad.AnnData,
    trajectory_df: pd.DataFrame,
) -> pd.DataFrame:
    """Assemble a wide-format weight-trajectory export: one row per mouse,
    all obs columns followed by one weight column per age week.

    Args:
        adata: The full AnnData object.
        trajectory_df: Long-format per-animal/per-age-week weight points, as
            returned by `get_weight_trajectory_points` (columns 'mouse_id',
            'sex', 'cohort_type', 'age_week', 'weight_g').

    Returns:
        DataFrame with all adata.obs columns (original order, one row per
        mouse appearing in trajectory_df), followed by 'week_<n>' columns in
        ascending week order. Weeks without a measurement for a mouse are
        left empty (NaN).
    """
    weight_wide = (
        trajectory_df.pivot(index="mouse_id", columns="age_week", values="weight_g")
        .sort_index(axis=1)
        .reset_index()
    )
    weight_wide.columns = ["mouse_id"] + [f"week_{w}" for w in weight_wide.columns[1:]]

    obs_subset = (
        adata.obs.loc[adata.obs["mouse_id"].isin(trajectory_df["mouse_id"])]
        .drop_duplicates(subset="mouse_id")
        .reset_index(drop=True)
    )

    combined = obs_subset.merge(weight_wide, on="mouse_id", how="left")
    log.info("Weight trajectory export: %d rows × %d columns", *combined.shape)
    return combined


def to_csv_bytes(df: pd.DataFrame) -> bytes:
    """Serialize DataFrame to CSV bytes with the required format.

    Format: comma-separated, decimal point '.', strings quoted with '"'.

    Args:
        df: DataFrame to serialize.

    Returns:
        UTF-8 encoded CSV bytes.
    """
    csv_str = df.to_csv(
        index=False,
        sep=",",
        decimal=".",
        quotechar='"',
        quoting=1,   # csv.QUOTE_ALL – every string field in double quotes
    )
    return csv_str.encode("utf-8")


def export_filename(param_ids: list[str]) -> str:
    """Generate a timestamped export filename.

    Args:
        param_ids: List of parameter IDs included in the export.

    Returns:
        Filename string, e.g. 'impc_export_GRS_011_001_20260429_142300.csv'.
    """
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    label = "_".join(param_ids[:2]) if param_ids else "data"
    return f"impc_export_{label}_{ts}.csv"
